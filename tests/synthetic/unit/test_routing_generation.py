"""Routing query generation correctness under edge and concurrent inputs."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from cogniverse_agents.gateway_agent import GatewayAgent, GatewayDeps, GatewayInput
from cogniverse_core.approval.training_schema import _validate_entities
from cogniverse_foundation.config.unified_config import (
    DSPyModuleConfig,
    OptimizerGenerationConfig,
)
from cogniverse_synthetic.approval.confidence_extractor import (
    SyntheticDataConfidenceExtractor,
)
from cogniverse_synthetic.dspy_modules import (
    EntityQueryValidationError,
    ValidatedEntityQueryGenerator,
    topic_content_words,
)
from cogniverse_synthetic.generators.base import (
    CONTENT_DROP_CATEGORIES,
    DROP_CATEGORIES,
    UNEXPECTED_DROP_CATEGORY,
    ContentRejection,
    GenerationTracker,
)
from cogniverse_synthetic.generators.entity_extraction import (
    EntityExtractionGenerator,
)
from cogniverse_synthetic.generators.routing import (
    DuplicateLabelFilter,
    RoutingGenerator,
)
from tests.agents.unit._recording_telemetry import RecordingTelemetryManager
from tests.utils.shipped_agents import shipped_planner_agent, shipped_route_agent

pytestmark = pytest.mark.unit


async def _extract_entities(text: str, tenant_id: str):
    entities = []
    for entity_text, entity_type in (
        ("Marie Curie", "PERSON"),
        ("TensorFlow", "TECHNOLOGY"),
        ("PyTorch", "TECHNOLOGY"),
    ):
        if entity_text in text:
            entities.append({"text": entity_text, "type": entity_type})
    return {"query": text, "entities": entities, "relationships": []}


async def _route_query(query: str, tenant_id: str):
    return {
        "query": query,
        "routed_to": "video_search_agent",
        "confidence": 0.73,
    }


def _routing_generator() -> RoutingGenerator:
    return RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=_route_query,
        optimizer_config=OptimizerGenerationConfig(
            optimizer_type="routing",
            dspy_modules={
                "query_generator": DSPyModuleConfig(
                    signature_class=(
                        "cogniverse_synthetic.dspy_signatures.GenerateEntityQuery"
                    ),
                    module_type="Predict",
                    metadata={"max_retries": 3},
                )
            },
        ),
    )


def _second_routing_sample() -> dict:
    """A second sample for saliency; different content preserves primary topic distinctiveness."""
    return {
        "description": "PyTorch deep learning and neural network training tutorial",
        "content_type": "video",
    }


def test_enhancement_annotates_only_complete_entity_tokens() -> None:
    generator = _routing_generator()
    entity = [{"text": "Go", "type": "TECHNOLOGY"}]

    assert generator._enhance_query("Google Cloud tutorial", entity) == (
        "Google Cloud tutorial"
    )
    assert generator._enhance_query("learn Go today", entity) == (
        "learn Go(TECHNOLOGY) today"
    )


def test_enhancement_annotates_every_complete_entity_occurrence() -> None:
    generator = _routing_generator()
    entity = [{"text": "computer", "type": "CONCEPT"}]

    assert (
        generator._enhance_query(
            "computer vision using a computer",
            entity,
        )
        == "computer(CONCEPT) vision using a computer(CONCEPT)"
    )


def test_enhancement_uses_longest_non_overlapping_entity_match() -> None:
    generator = _routing_generator()
    entities = [
        {"text": "Marie Curie", "type": "PERSON"},
        {"text": "Curie", "type": "ORGANIZATION"},
    ]

    assert generator._enhance_query(
        "Marie Curie discovered radium with Curie notebooks",
        entities,
    ) == ("Marie Curie(PERSON) discovered radium with Curie(ORGANIZATION) notebooks")


def test_enhancement_never_reannotates_inserted_entity_types() -> None:
    generator = _routing_generator()
    entities = [
        {"text": "Python", "type": "TECHNOLOGY"},
        {"text": "technology", "type": "CONCEPT"},
    ]

    assert generator._enhance_query("Python technology", entities) == (
        "Python(TECHNOLOGY) technology(CONCEPT)"
    )


@pytest.mark.asyncio
async def test_generate_extracts_salient_topic_before_labeling_and_query_generation() -> (
    None
):
    """Topic is extracted via saliency (most distinctive 6-word span)."""
    long_caption = {
        "segment_description": (
            "A man wearing a white tank top stands near a wire mesh fence at a "
            "sporting event. Spectators line the field while the athlete prepares "
            "to throw the disc. Rolling hills and a sunny park are visible in the "
            "background."
        )
    }
    # Saliency extracts the most distinctive 6-word span
    expected_topic = "man wearing a white tank top"
    entity_calls = []

    async def label_entities(*, sampled_content, target_count, tenant_id):
        # Filter to just the primary content topic for assertion
        primary_topics = [
            c["topic"]
            for c in sampled_content
            if "white tank top" in c.get("topic", "")
        ]
        entity_calls.append(
            {
                "primary_topic": primary_topics[0] if primary_topics else None,
                "target_count": target_count,
                "tenant_id": tenant_id,
            }
        )
        return [
            SimpleNamespace(
                entities=[{"text": "man", "type": "PERSON"}],
                relationships=[],
            )
        ]

    class _CapturingQueryGenerator:
        max_retries = 3

        def __init__(self):
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning="Used the supplied entity.",
                _retry_count=0,
                _max_retries=self.max_retries,
            )

    generator = _routing_generator()
    generator.entity_labeler.generate = label_entities
    query_generator = _CapturingQueryGenerator()
    generator.query_generator = query_generator

    examples = await generator.generate(
        [long_caption, _second_routing_sample()],
        target_count=1,
        tenant_id="tenant-a",
    )

    assert entity_calls[0]["primary_topic"] == expected_topic
    assert entity_calls[0]["target_count"] == 1
    assert entity_calls[0]["tenant_id"] == "tenant-a"
    assert query_generator.calls[0]["topics"] == expected_topic
    assert query_generator.calls[0]["entities"] == ["man"]
    assert query_generator.calls[0]["entity_types"] == ["PERSON"]
    assert examples[0].query == f"find {expected_topic}"
    assert examples[0].entities == [{"text": "man", "type": "PERSON"}]


@pytest.mark.asyncio
async def test_generate_dedupes_casefold_entity_texts_before_storage() -> None:
    source = {"segment_description": "sporting event"}
    entity_calls = []

    async def label_entities(*, sampled_content, target_count, tenant_id):
        # Record primary topic for assertion
        primary = [c for c in sampled_content if "sporting" in c.get("topic", "")]
        entity_calls.append(
            {
                "primary_topic": primary[0]["topic"] if primary else None,
                "target_count": target_count,
                "tenant_id": tenant_id,
            }
        )
        return [
            SimpleNamespace(
                entities=[
                    {"text": "man", "type": "PERSON"},
                    {"text": "man", "type": "PERSON"},
                    {"text": "spectators", "type": "PERSON"},
                    {"text": "Spectators", "type": "PERSON"},
                ],
                relationships=[],
            )
        ]

    class _CapturingQueryGenerator:
        max_retries = 3

        def __init__(self):
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                query="find man and spectators at sporting event",
                reasoning="Used the deduped entity set.",
                _retry_count=0,
                _max_retries=self.max_retries,
            )

    generator = _routing_generator()
    generator.entity_labeler.generate = label_entities
    query_generator = _CapturingQueryGenerator()
    generator.query_generator = query_generator

    examples = await generator.generate(
        [source, _second_routing_sample()],
        target_count=1,
        tenant_id="tenant-a",
    )

    assert entity_calls[0]["primary_topic"] == "sporting event"
    assert entity_calls[0]["target_count"] == 1
    assert entity_calls[0]["tenant_id"] == "tenant-a"
    assert query_generator.calls == [
        {
            "topics": "sporting event",
            "entities": ["man", "spectators"],
            "entity_types": ["PERSON", "PERSON"],
        }
    ]
    assert examples[0].query == "find man and spectators at sporting event"
    assert examples[0].entities == [
        {"text": "man", "type": "PERSON"},
        {"text": "spectators", "type": "PERSON"},
    ]


def test_validation_does_not_accept_entity_as_substring_of_another_word() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=1)
    calls = 0

    def generate(**kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            query="Google Cloud tutorial",
            reasoning="The generated query is unrelated.",
        )

    generator.generate = generate

    with pytest.raises(
        EntityQueryValidationError,
        match=("Entity query validation failed after 1 attempt for entities: Go"),
    ):
        generator.forward(
            topics="cloud",
            entities=["Go"],
            entity_types=["TECHNOLOGY"],
        )

    assert calls == 1


def test_validation_retries_until_every_complete_entity_is_present() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=2)
    outputs = iter(
        [
            SimpleNamespace(
                query="find practical lessons for PyTorch",
                reasoning="Pluralized one entity.",
            ),
            SimpleNamespace(
                query="find a practical lesson for PyTorch",
                reasoning="Used both exact entities.",
            ),
        ]
    )

    generator.generate = lambda **kwargs: next(outputs)

    result = generator.forward(
        topics="practical PyTorch",
        entities=["practical lesson", "PyTorch"],
        entity_types=["EVENT", "TECHNOLOGY"],
    )

    assert result.query == "find a practical lesson for PyTorch"
    assert result.reasoning == "Used both exact entities."
    assert result._retry_count == 1
    assert result._max_retries == 2


def test_validation_rejects_query_that_omits_one_multiword_entity() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=1)
    generator.generate = lambda **kwargs: SimpleNamespace(
        query="find Curie notebooks about radium",
        reasoning="Used only part of the person name.",
    )

    with pytest.raises(
        EntityQueryValidationError,
        match=(
            "Entity query validation failed after 1 attempt for entities: "
            "Marie Curie, radium"
        ),
    ):
        generator.forward(
            topics="radioactivity",
            entities=["Marie Curie", "radium"],
            entity_types=["PERSON", "CONCEPT"],
        )


def test_validation_preserves_punctuated_entity_identity_at_dspy_boundary() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=1)
    observed_inputs = []

    def generate(**kwargs):
        observed_inputs.append(kwargs)
        return SimpleNamespace(
            query="show Washington, D.C. policy reports from Meta AI",
            reasoning="Used both complete entities.",
        )

    generator.generate = generate

    result = generator.forward(
        topics="policy",
        entities=["Washington, D.C.", "Meta AI"],
        entity_types=["PLACE", "ORGANIZATION"],
    )

    assert result.query == "show Washington, D.C. policy reports from Meta AI"
    assert observed_inputs == [
        {
            "topics": "policy",
            "topic_words": '["policy"]',
            "entities": '["Washington, D.C.", "Meta AI"]',
            "entity_types": '["PLACE", "ORGANIZATION"]',
            "rejected_queries": "[]",
        }
    ]


def test_validation_rejects_separated_fragments_of_punctuated_entity() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=1)
    generator.generate = lambda **kwargs: SimpleNamespace(
        query="compare Washington reports with D.C. reports",
        reasoning="Separated one entity into two fragments.",
    )

    with pytest.raises(
        EntityQueryValidationError,
        match=r"Entity query validation failed after 1 attempt for entities:.*Washington",
    ):
        generator.forward(
            topics="policy",
            entities=["Washington, D.C."],
            entity_types=["PLACE"],
        )


def test_validation_allows_case_change_for_complete_query_span() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=1)
    generator.generate = lambda **kwargs: SimpleNamespace(
        query="show washington, d.c. policy reports",
        reasoning="Used the complete place name with query casing.",
    )

    result = generator.forward(
        topics="policy",
        entities=["Washington, D.C."],
        entity_types=["PLACE"],
    )

    assert result.query == "show washington, d.c. policy reports"


BUMPER_PLATES_TOPIC = "several large, colorful bumper plates, some"
BUMPER_PLATES_ENTITY = "several large, colorful bumper plates"
BUMPER_PLATES_TOPIC_WORDS = (
    '["several", "large", "colorful", "bumper", "plates", "some"]'
)


def test_validation_feeds_rejected_queries_back_until_every_topic_word_is_present() -> (
    None
):
    generator = ValidatedEntityQueryGenerator(max_retries=3)
    observed_inputs = []
    outputs = iter(
        [
            SimpleNamespace(
                query="find videos of several large, colorful bumper plates",
                reasoning="Used the complete entity.",
            ),
            SimpleNamespace(
                query=(
                    "find several large, colorful bumper plates, some stacked "
                    "against a wall"
                ),
                reasoning="Kept the entity and every topic word.",
            ),
        ]
    )

    def generate(**kwargs):
        observed_inputs.append(kwargs)
        return next(outputs)

    generator.generate = generate

    result = generator.forward(
        topics=BUMPER_PLATES_TOPIC,
        entities=[BUMPER_PLATES_ENTITY],
        entity_types=["CONCEPT"],
    )

    assert result.query == (
        "find several large, colorful bumper plates, some stacked against a wall"
    )
    assert result._retry_count == 1
    assert result._max_retries == 3
    assert observed_inputs == [
        {
            "topics": BUMPER_PLATES_TOPIC,
            "topic_words": BUMPER_PLATES_TOPIC_WORDS,
            "entities": '["several large, colorful bumper plates"]',
            "entity_types": '["CONCEPT"]',
            "rejected_queries": "[]",
        },
        {
            "topics": BUMPER_PLATES_TOPIC,
            "topic_words": BUMPER_PLATES_TOPIC_WORDS,
            "entities": '["several large, colorful bumper plates"]',
            "entity_types": '["CONCEPT"]',
            "rejected_queries": (
                '[{"query": "find videos of several large, colorful bumper '
                'plates", "missing_entities": [], "missing_topic_words": '
                '["some"]}]'
            ),
        },
    ]


def test_validation_exhaustion_names_every_rejected_query_and_omission() -> None:
    generator = ValidatedEntityQueryGenerator(max_retries=2)
    outputs = iter(
        [
            SimpleNamespace(
                query="find several large colorful bumper plates",
                reasoning="Dropped the comma.",
            ),
            SimpleNamespace(query=None, reasoning="No query."),
        ]
    )
    generator.generate = lambda **kwargs: next(outputs)

    with pytest.raises(EntityQueryValidationError) as error:
        generator.forward(
            topics=BUMPER_PLATES_TOPIC,
            entities=[BUMPER_PLATES_ENTITY],
            entity_types=["CONCEPT"],
        )

    assert str(error.value) == (
        "Entity query validation failed after 2 attempts for entities: "
        "several large, colorful bumper plates; topic words: several, large, "
        "colorful, bumper, plates, some; rejected queries: "
        '[{"query": "find several large colorful bumper plates", '
        '"missing_entities": ["several large, colorful bumper plates"], '
        '"missing_topic_words": ["some"]}, '
        '{"query": "", '
        '"missing_entities": ["several large, colorful bumper plates"], '
        '"missing_topic_words": ["several", "large", "colorful", "bumper", '
        '"plates", "some"]}]'
    )


def test_topic_content_words_are_distinct_long_words_in_topic_order() -> None:
    assert topic_content_words("Plates and plates, some PLATES near a rack") == [
        "Plates",
        "some",
        "near",
        "rack",
    ]
    assert topic_content_words("a man on it") == []


def test_routing_generator_requires_production_entity_extractor() -> None:
    with pytest.raises(ValueError, match="^entity_extractor is required$"):
        RoutingGenerator(
            entity_extractor=None,
            optimizer_config=_routing_generator().optimizer_config,
        )


def test_query_generator_uses_configured_module_and_retry_limit() -> None:
    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=_route_query,
        optimizer_config=OptimizerGenerationConfig(
            optimizer_type="routing",
            dspy_modules={
                "query_generator": DSPyModuleConfig(
                    signature_class=(
                        "cogniverse_synthetic.dspy_signatures.GenerateEntityQuery"
                    ),
                    module_type="Predict",
                    metadata={"max_retries": 7},
                )
            },
        ),
    )

    query_generator = generator._get_query_generator()

    assert query_generator.max_retries == 7
    assert query_generator.generate.__class__.__name__ == "Predict"


async def test_generation_skips_content_without_canonical_topic(caplog) -> None:
    class _TopicQueryGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning=f"Used {kwargs['topics']} from this source item.",
                _retry_count=0,
                _max_retries=3,
            )

    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _TopicQueryGenerator()

    with caplog.at_level("WARNING", logger="cogniverse_synthetic.generators.routing"):
        examples = await generator.generate(
            sampled_content=[
                {
                    "schema_name": "document_text",
                    "embedding_type": "single_vector",
                },
                {"topic": "TensorFlow tutorial video"},
                {"topic": "PyTorch deep learning guide"},
            ],
            target_count=2,
            tenant_id="acme:routing",
        )

    assert [
        (example.query, example.enhanced_query, example.chosen_agent)
        for example in examples
    ] == [
        (
            "find TensorFlow tutorial video",
            "find TensorFlow(TECHNOLOGY) tutorial video",
            "video_search_agent",
        ),
        (
            "find PyTorch deep learning guide",
            "find PyTorch(TECHNOLOGY) deep learning guide",
            "video_search_agent",
        ),
    ]
    assert [record.getMessage() for record in caplog.records] == [
        "Skipping sampled routing item without a topic"
    ]


async def test_generation_rejects_batch_without_any_canonical_topic() -> None:
    with pytest.raises(ValueError) as error:
        await RoutingGenerator(
            entity_extractor=_extract_entities,
            routing_decider=_route_query,
            optimizer_config=_routing_generator().optimizer_config,
        ).generate(
            sampled_content=[
                {"topic": "tutorial video"},
                {"topic": "tutorial video"},
            ],
            target_count=1,
            tenant_id="acme:routing",
        )

    assert str(error.value) == "sampled routing content requires a non-empty topic"


async def test_generation_uses_canonical_topic_string_for_query_generation() -> None:
    class _SourceQueryGenerator:
        max_retries = 3

        def __init__(self) -> None:
            self.inputs = []

        def __call__(self, **kwargs):
            self.inputs.append(kwargs)
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning=f"Used {kwargs['topics']} from this source item.",
                _retry_count=0,
                _max_retries=3,
            )

    captured_entity_labeler_inputs = []
    captured_entity_queries = []

    async def extract_entities(text: str, tenant_id: str):
        captured_entity_queries.append((text, tenant_id))
        return await _extract_entities(text, tenant_id)

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    query_generator = _SourceQueryGenerator()
    generator.query_generator = query_generator
    real_entity_labeler_generate = generator.entity_labeler.generate

    async def capture_entity_labeler_generate(
        *, sampled_content, target_count, **kwargs
    ):
        captured_entity_labeler_inputs.append((sampled_content, target_count, kwargs))
        return await real_entity_labeler_generate(
            sampled_content=sampled_content,
            target_count=target_count,
            **kwargs,
        )

    generator.entity_labeler.generate = capture_entity_labeler_generate

    examples = await generator.generate(
        sampled_content=[
            {
                "description": "TensorFlow deployment guide",
                "audio_transcript": "PyTorch and TensorFlow clip",
                "schema_name": "video_segments",
                "embedding_type": "multi_vector",
            },
            _second_routing_sample(),
        ],
        target_count=1,
        tenant_id="acme:routing",
    )

    # Saliency extracts the most distinctive span
    assert (
        captured_entity_labeler_inputs[0][0][0]["topic"]
        == "TensorFlow deployment guide"
    )
    assert captured_entity_labeler_inputs[0][1] == 1
    assert captured_entity_queries[0] == ("TensorFlow deployment guide", "acme:routing")
    assert query_generator.inputs[0]["topics"] == "TensorFlow deployment guide"
    assert query_generator.inputs[0]["entities"] == ["TensorFlow"]
    assert query_generator.inputs[0]["entity_types"] == ["TECHNOLOGY"]
    assert examples[0].query == "find TensorFlow deployment guide"
    assert examples[0].enhanced_query == (
        "find TensorFlow(TECHNOLOGY) deployment guide"
    )


async def test_generation_rejects_content_without_extracted_entities() -> None:
    async def extract_entities(text: str, tenant_id: str):
        return {"query": text, "entities": [], "relationships": []}

    class _UnexpectedQueryGenerator:
        max_retries = 3

        def __init__(self):
            self.calls = 0

        def __call__(self, **kwargs):
            self.calls += 1
            raise AssertionError("query LM must not receive an empty entity set")

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    query_generator = _UnexpectedQueryGenerator()
    generator.query_generator = query_generator

    with pytest.raises(ValueError) as error:
        await generator.generate(
            sampled_content=[
                {
                    "title": "Radioactivity research",
                    "description": "A document with no named entities.",
                    "schema_name": "document",
                },
                _second_routing_sample(),
            ],
            target_count=1,
            tenant_id="acme:routing",
        )

    # Each topic is drawn once: neither yields entities
    assert str(error.value) == (
        "RoutingGenerator generated 0 unique grounded examples but target_count=1; "
        "source_context=2 routing candidate draws from 2 sampled content items"
    )
    assert str(error.value.__cause__) == (
        "EntityExtractionGenerator generated 0 unique grounded examples but "
        "target_count=1; source_context=1 unique source texts, 1 without entities"
    )
    assert query_generator.calls == 0


async def test_generation_keeps_source_query_entities_and_agent_aligned() -> None:
    class _SourceQueryGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning=f"Used the supplied topic {kwargs['topics']}.",
                _retry_count=0,
                _max_retries=3,
            )

    async def _route_aligned_query(query: str, tenant_id: str):
        assert tenant_id == "acme:routing"
        return {
            "query": query,
            "routed_to": (
                "document_agent" if "TensorFlow" in query else "video_search_agent"
            ),
            "confidence": 0.81 if "TensorFlow" in query else 0.67,
        }

    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=_route_aligned_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _SourceQueryGenerator()

    examples = await generator.generate(
        sampled_content=[
            {
                "topic": "guide to TensorFlow",
                "schema_name": "document_text",
                "embedding_type": "single_vector",
            },
            {
                "topic": "tutorial on PyTorch",
                "schema_name": "video_segments",
                "embedding_type": "multi_vector",
            },
        ],
        target_count=2,
        tenant_id="acme:routing",
    )

    assert [
        {
            "query": example.query,
            "entities": example.entities,
            "enhanced_query": example.enhanced_query,
            "chosen_agent": example.chosen_agent,
            "routing_confidence": example.routing_confidence,
        }
        for example in examples
    ] == [
        {
            "query": "find guide to TensorFlow",
            "entities": [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "enhanced_query": "find guide to TensorFlow(TECHNOLOGY)",
            "chosen_agent": "document_agent",
            "routing_confidence": 0.81,
        },
        {
            "query": "find tutorial on PyTorch",
            "entities": [{"text": "PyTorch", "type": "TECHNOLOGY"}],
            "enhanced_query": "find tutorial on PyTorch(TECHNOLOGY)",
            "chosen_agent": "video_search_agent",
            "routing_confidence": 0.67,
        },
    ]


# Two topics whose grounded queries can coincide: GUIDE_QUERY carries every
# content word of both, so the second topic can come back with the first
# topic's query. The cooking item has no entity, and gives the saliency a
# contrasting record.
INSTALL, VIDEOS = "TensorFlow install guide", "TensorFlow guide videos"
COOKING = "cooking recipes and kitchen tips"
GUIDE_TOPICS = [{"topic": INSTALL}, {"topic": VIDEOS}, {"topic": COOKING}]
GUIDE_QUERY = "find TensorFlow install guide videos"
COOKING_DROP = (
    COOKING,
    "ungrounded_source",
    "EntityExtractionGenerator generated 0 unique grounded examples but "
    "target_count=1; source_context=1 unique source texts, 1 without entities",
)
GUIDE_DUPLICATE_REASON = (
    f"RoutingGenerator generated duplicate query {GUIDE_QUERY!r} "
    "(entities=(('TensorFlow', 'TECHNOLOGY'),), chosen_agent='video_search_agent')"
)


class _QuerySequence:
    """Answers each draw with the next query, recording the topics drawn."""

    max_retries = 3

    def __init__(self, queries: list[str]) -> None:
        self.queries = iter(queries)
        self.topics: list[str] = []

    def __call__(self, **kwargs):
        self.topics.append(kwargs["topics"])
        return SimpleNamespace(
            query=next(self.queries),
            reasoning=f"Draw {len(self.topics)}.",
            _retry_count=0,
            _max_retries=3,
        )


def _guide_generator(queries: list[str], routing_decider=_route_query):
    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=routing_decider,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _QuerySequence(queries)
    return generator


async def test_a_topic_with_a_kept_example_is_not_drawn_again() -> None:
    """The TensorFlow topic yields its example on the first draw and is never
    drawn again; the other topic has no entity, is dropped once, and is not
    drawn again, so the run ends one example short."""
    generator = _guide_generator([GUIDE_QUERY])
    tracker = GenerationTracker(optimizer="routing", target_count=2, floor_count=1)

    examples = await generator.generate(
        sampled_content=[{"topic": INSTALL}, {"topic": COOKING}],
        target_count=2,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [(example.query, example.chosen_agent) for example in examples] == [
        (GUIDE_QUERY, "video_search_agent")
    ]
    assert generator.query_generator.topics == [INSTALL]
    assert [example.enhanced_query for example in examples] == [
        "find TensorFlow(TECHNOLOGY) install guide videos"
    ]
    assert tracker.to_metadata()["shortfall_count"] == 1
    assert generator._routing_candidate_budget(2) == 10
    assert [(drop.candidate, drop.category) for drop in tracker.dropped_examples] == [
        (COOKING, "ungrounded_source")
    ]
    assert (tracker.returned_count, tracker.surplus_exhausted) == (1, True)


@pytest.mark.asyncio
async def test_generation_fills_quota_after_one_duplicate() -> None:
    """A draw whose query duplicates a kept one is dropped, and its topic,
    still without an example, is drawn again."""
    generator = _guide_generator(
        [GUIDE_QUERY, GUIDE_QUERY, "find TensorFlow guide videos online"]
    )
    tracker = GenerationTracker(optimizer="routing", target_count=2, floor_count=1)

    examples = await generator.generate(
        sampled_content=GUIDE_TOPICS,
        target_count=2,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [(example.query, example.enhanced_query) for example in examples] == [
        (GUIDE_QUERY, "find TensorFlow(TECHNOLOGY) install guide videos"),
        (
            "find TensorFlow guide videos online",
            "find TensorFlow(TECHNOLOGY) guide videos online",
        ),
    ]
    assert [example.chosen_agent for example in examples] == ["video_search_agent"] * 2
    assert [example.routing_confidence for example in examples] == [0.73] * 2
    assert tracker.to_metadata()["dropped_count"] == 2
    assert generator.query_generator.topics == [
        INSTALL,
        VIDEOS,
        VIDEOS,
    ]
    assert [
        (drop.candidate, drop.category, drop.reason)
        for drop in tracker.dropped_examples
    ] == [
        COOKING_DROP,
        (GUIDE_QUERY, "duplicate_label", GUIDE_DUPLICATE_REASON),
    ]
    assert (tracker.returned_count, tracker.surplus_exhausted) == (2, False)


@pytest.mark.asyncio
async def test_generation_stops_after_duplicate_streak_is_exhausted() -> None:
    """After target_count consecutive duplicate queries, the draw stops."""
    routing_calls = []

    async def _counted_route(query: str, tenant_id: str):
        assert tenant_id == "acme:routing"
        routing_calls.append(query)
        return await _route_query(query, tenant_id)

    generator = _guide_generator([GUIDE_QUERY] * 3, routing_decider=_counted_route)
    tracker = GenerationTracker(optimizer="routing", target_count=2, floor_count=1)

    examples = await generator.generate(
        sampled_content=GUIDE_TOPICS,
        target_count=2,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [example.query for example in examples] == [GUIDE_QUERY]
    assert [example.enhanced_query for example in examples] == [
        "find TensorFlow(TECHNOLOGY) install guide videos"
    ]
    assert generator.query_generator.topics == [
        INSTALL,
        VIDEOS,
        VIDEOS,
    ]
    assert routing_calls == [GUIDE_QUERY] * 3
    assert tracker.to_metadata()["shortfall_count"] == 1
    assert [
        (drop.candidate, drop.category, drop.reason)
        for drop in tracker.dropped_examples
    ] == [
        COOKING_DROP,
        (GUIDE_QUERY, "duplicate_label", GUIDE_DUPLICATE_REASON),
        (GUIDE_QUERY, "duplicate_label", GUIDE_DUPLICATE_REASON),
    ]
    assert (tracker.returned_count, tracker.surplus_exhausted) == (1, True)


async def test_items_sharing_a_topic_yield_one_example_and_record_the_rest() -> None:
    """Two sampled items with one topic: a second draw of it would reword the
    query and be labelled again, so it yields one example, and once every
    topic has its example the missing one is a recorded drop."""
    generator = _guide_generator([GUIDE_QUERY, "find PyTorch tutorial lessons"])
    tracker = GenerationTracker(optimizer="routing", target_count=3, floor_count=1)

    examples = await generator.generate(
        sampled_content=[{"topic": INSTALL}] * 2 + [{"topic": "PyTorch tutorial"}],
        target_count=3,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [example.query for example in examples] == [
        GUIDE_QUERY,
        "find PyTorch tutorial lessons",
    ]
    assert generator.query_generator.topics == [INSTALL, "PyTorch tutorial"]
    assert [
        (drop.candidate, drop.category, drop.reason)
        for drop in tracker.dropped_examples
    ] == [
        (
            INSTALL,
            "duplicate_label",
            "every one of the 2 sampled topics was drawn: 2 have an example and "
            "0 were rejected at entity labelling; a topic yields one example per "
            "generation",
        )
    ]
    assert tracker.to_metadata()["shortfall_count"] == 1
    assert tracker.surplus_exhausted is True


def test_duplicate_label_filter_golden() -> None:
    """Complete golden: duplicate detection is a pure state machine.

    Feed an explicit sequence of canonical labels, assert exact decisions,
    exact kept-label set, and exact drop errors. No LM, no mock, no fixture
    contortion — the contract is expressed directly.
    """
    filter_ = DuplicateLabelFilter()
    target_count = 3

    # Build the canonical label sequence: mix of unique, duplicate, streak
    labels = [
        # Label 0: unique → keep
        ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent"),
        # Label 1: duplicate of 0 → drop, streak=1
        ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent"),
        # Label 2: unique → keep, streak resets
        ("find PyTorch", (("PyTorch", "TECHNOLOGY"),), "video_search_agent"),
        # Label 3: duplicate of 0 → drop, streak=1
        ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent"),
        # Label 4: duplicate of 2 → drop, streak=2
        ("find PyTorch", (("PyTorch", "TECHNOLOGY"),), "video_search_agent"),
        # Label 5: duplicate of 0 → drop, streak=3 (== target_count) → stop
        ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent"),
        # Label 6: never reached
        ("find Marie Curie", (("Marie Curie", "PERSON"),), "research_agent"),
    ]

    # Expected decisions for each label
    expected_decisions = [
        "keep",  # 0: unique
        "drop",  # 1: dup of 0, streak=1
        "keep",  # 2: unique, streak resets
        "drop",  # 3: dup of 0, streak=1
        "drop",  # 4: dup of 2, streak=2
        "stop",  # 5: dup of 0, streak=3 == target_count
    ]

    # Expected error messages (None for keep, exact message for drop/stop)
    expected_errors = [
        None,
        (
            "RoutingGenerator generated duplicate query 'find TensorFlow' "
            "(entities=(('TensorFlow', 'TECHNOLOGY'),), "
            "chosen_agent='video_search_agent')"
        ),
        None,
        (
            "RoutingGenerator generated duplicate query 'find TensorFlow' "
            "(entities=(('TensorFlow', 'TECHNOLOGY'),), "
            "chosen_agent='video_search_agent')"
        ),
        (
            "RoutingGenerator generated duplicate query 'find PyTorch' "
            "(entities=(('PyTorch', 'TECHNOLOGY'),), "
            "chosen_agent='video_search_agent')"
        ),
        (
            "RoutingGenerator generated duplicate query 'find TensorFlow' "
            "(entities=(('TensorFlow', 'TECHNOLOGY'),), "
            "chosen_agent='video_search_agent')"
        ),
    ]

    # Run the filter on all labels up to the stop
    actual_decisions = []
    actual_errors = []
    for label in labels:
        decision, error = filter_.check(label, target_count)
        actual_decisions.append(decision)
        actual_errors.append(str(error) if error else None)
        if decision == "stop":
            break

    # Assert exact decision sequence
    assert actual_decisions == expected_decisions

    # Assert exact error messages
    assert actual_errors == expected_errors

    # Assert exact kept labels (the unique ones)
    assert filter_.seen_count == 2
    assert filter_.seen_labels == {
        ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent"),
        ("find PyTorch", (("PyTorch", "TECHNOLOGY"),), "video_search_agent"),
    }

    # Assert final streak count
    assert filter_.duplicate_streak == 3


def test_duplicate_label_filter_drops_a_query_labelled_differently() -> None:
    """A query is one training example: drawn again with other entities or
    another gateway decision, it is still the same query."""
    filter_ = DuplicateLabelFilter()
    first = ("find TensorFlow", (("TensorFlow", "TECHNOLOGY"),), "video_search_agent")
    relabelled = (
        "find TensorFlow",
        (("TensorFlow", "ORGANIZATION"),),
        "document_agent",
    )

    decisions = [filter_.check(label, 5) for label in (first, relabelled)]

    assert [
        (decision, str(error) if error else None) for decision, error in decisions
    ] == [
        ("keep", None),
        (
            "drop",
            "RoutingGenerator generated duplicate query 'find TensorFlow' "
            "(entities=(('TensorFlow', 'ORGANIZATION'),), "
            "chosen_agent='document_agent')",
        ),
    ]
    assert filter_.seen_labels == {first}


async def test_a_query_the_gateway_routes_differently_twice_is_kept_once() -> None:
    """The gateway may route one query to different agents on two draws; the
    second draw is a duplicate query, dropped, and its topic drawn again, so
    the service never receives the same query twice."""
    agents = iter(["video_search_agent", "document_agent", "video_search_agent"])

    async def _wavering_route(query: str, tenant_id: str):
        return {"query": query, "routed_to": next(agents), "confidence": 0.73}

    generator = _guide_generator(
        [GUIDE_QUERY, GUIDE_QUERY, "find TensorFlow guide videos online"],
        routing_decider=_wavering_route,
    )
    tracker = GenerationTracker(optimizer="routing", target_count=2, floor_count=1)

    examples = await generator.generate(
        sampled_content=GUIDE_TOPICS,
        target_count=2,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [(example.query, example.chosen_agent) for example in examples] == [
        (GUIDE_QUERY, "video_search_agent"),
        ("find TensorFlow guide videos online", "video_search_agent"),
    ]
    assert generator.query_generator.topics == [INSTALL, VIDEOS, VIDEOS]
    assert tracker.returned_count == 2
    assert [
        (drop.category, drop.candidate, drop.reason)
        for drop in tracker.dropped_examples
    ] == [
        (COOKING_DROP[1], COOKING, COOKING_DROP[2]),
        (
            "duplicate_label",
            GUIDE_QUERY,
            f"RoutingGenerator generated duplicate query {GUIDE_QUERY!r} "
            "(entities=(('TensorFlow', 'TECHNOLOGY'),), "
            "chosen_agent='document_agent')",
        ),
    ]


async def test_generation_preserves_actual_gateway_routing_decision() -> None:
    class _SourceQueryGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query="find TensorFlow video",
                reasoning="Used the exact source entity and modality.",
                _retry_count=0,
                _max_retries=3,
            )

    class _VideoEntityModel:
        def predict_entities(self, query, labels, threshold):
            return [{"text": "video", "label": "video_content", "score": 0.91}]

    gateway = GatewayAgent(deps=GatewayDeps())
    gateway.set_routes(shipped_route_agent, shipped_planner_agent)
    gateway.telemetry_manager = RecordingTelemetryManager()
    gateway._gliner_model = _VideoEntityModel()
    gateway_calls = []
    gateway_outputs = []

    async def route_with_gateway(query: str, tenant_id: str):
        gateway_calls.append((query, tenant_id))
        output = await gateway.process(GatewayInput(query=query, tenant_id=tenant_id))
        gateway_outputs.append(output)
        return output

    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=route_with_gateway,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _SourceQueryGenerator()

    examples = await generator.generate(
        sampled_content=[{"topic": "TensorFlow video"}, _second_routing_sample()],
        target_count=1,
        tenant_id="acme:routing",
    )

    assert gateway_calls == [("find TensorFlow video", "acme:routing")]
    assert examples[0].chosen_agent == "search_agent"
    for example in examples:
        assert example.routing_confidence == gateway_outputs[0].confidence
        assert example.metadata["_outcome_metadata"] == {
            "observed": True,
            "required_field_semantics": {
                "routing_confidence": "observed_gateway_confidence",
                "search_quality": "unobserved_zero_sentinel",
                "agent_success": "unobserved_false_sentinel",
                "processing_time": "unobserved_zero_sentinel",
            },
        }
        assert SyntheticDataConfidenceExtractor().get_confidence_breakdown(
            example.model_dump()
        ) == {
            "schema": "RoutingExperienceSchema",
            "confidence_field": "routing_confidence",
            "final_confidence": gateway_outputs[0].confidence,
            "outcome_observed": True,
            "requires_human_review": False,
        }


@pytest.mark.parametrize(
    ("confidence", "rendered"),
    [
        pytest.param(None, "None", id="missing"),
        pytest.param(True, "True", id="boolean"),
        pytest.param(1, "1", id="integer"),
        pytest.param("0.73", "'0.73'", id="string"),
        pytest.param(float("nan"), "nan", id="non-finite"),
        pytest.param(1.01, "1.01", id="above-range"),
    ],
)
async def test_generation_rejects_noncanonical_gateway_confidence(
    confidence, rendered
) -> None:
    class _SourceQueryGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query="find TensorFlow video",
                reasoning="Used the exact source entity and modality.",
                _retry_count=0,
                _max_retries=3,
            )

    async def route_with_invalid_confidence(query: str, tenant_id: str):
        decision = {"query": query, "routed_to": "search_agent"}
        if confidence is not None:
            decision["confidence"] = confidence
        return decision

    generator = RoutingGenerator(
        entity_extractor=_extract_entities,
        routing_decider=route_with_invalid_confidence,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _SourceQueryGenerator()

    with pytest.raises(ValueError) as error:
        await generator.generate(
            sampled_content=[{"topic": "TensorFlow video"}, _second_routing_sample()],
            target_count=1,
            tenant_id="acme:routing",
        )

    assert str(error.value) == (
        "routing decision confidence must be a finite float between 0 and 1; "
        f"got {rendered}"
    )


# Five records the seeded tenant sampled for a routing request, verbatim.
RECORDED_ROUTING_SAMPLE = [
    {
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "source_id": "ad10d4d00bde8e6aaf479ec572da90c3ea359446e64749bbe75158eb4c22c1e4",
        "segment_id": 1,
        "description": (
            "A man wearing a green cap, a tan and black jacket, and black gloves "
            "is using a shovel to clear snow in a snowy outdoor area with stone "
            "walls. He leans forward and lifts the shovel to move a pile of snow "
            "while standing in front of a stone structure."
        ),
    },
    {
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "source_id": "739064ebcf629a4ca93a7bb50177ff6cdab0d539a8008bba1dae766b957f8f2d",
        "segment_id": 0,
        "description": (
            "These frames show a night softball or baseball game played on a dirt "
            "and grass field under bright stadium lights. Players in uniforms "
            "move across the field, including a runner rounding a base and a "
            "fielder in a blue jersey preparing to catch a ball. Several cars are "
            "parked behind a fence in the background, and no text is visible."
        ),
    },
    {
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "source_id": "a1e071ec33a0937c3cb67ab4780f9c3214cf00c36fe4e0dbf9991fc679bf3b17",
        "segment_id": 4,
        "description": (
            'A man in a white lab coat with a stethoscope and the name "Andrew S. '
            '... MD" stands in a medical setting with cabinets, a sink, and a '
            "computer monitor. The scene then cuts to a person wearing a white "
            "coat and blue overalls who is using a blue shovel to move snow "
            "outdoors."
        ),
    },
    {
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "source_id": "7a3f548576b6e9070d4604e883c6a98c78e22c2862a21af70d57e887457f047d",
        "segment_id": 0,
        "description": (
            "A man in a yellow t-shirt is shown outdoors in a wooded area, "
            "initially looking down at a red bag and a small torch. The sequence "
            "then focuses on a small campfire being built on the ground using "
            "logs, dry grass, and a blue tarp. In the final frames, the fire "
            "catches and begins to burn with small orange flames."
        ),
    },
    {
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "source_id": "178dd6860d6bdc47cf1bd29a1ce6b29b684d8674a31fd58c9bb18e8b7064558c",
        "segment_id": 0,
        "description": (
            "In a gym setting with a red door and a metal rolling door, a man in "
            "a black shirt and shorts performs a clean and jerk with a barbell. "
            "He starts by pulling the weighted bar from the floor to his "
            "shoulders, then drives it upward to catch it in a front rack "
            "position before lowering it back down. The barbell is loaded with "
            "several large, colorful bumper plates, some of which feature the "
            'text "ELEIKO."'
        ),
    },
]
# What the entity agent returned for each sampled topic in that run.
RECORDED_TOPIC_ENTITIES = {
    "snowy outdoor area with stone walls": [
        {"text": "snowy outdoor area", "type": "PLACE"},
        {"text": "stone walls", "type": "CONCEPT"},
    ],
    "grass field under bright stadium lights": [],
    "white coat and blue overalls who": [
        {"text": "white coat", "type": "CONCEPT"},
        {"text": "blue overalls", "type": "CONCEPT"},
    ],
    "yellow t-shirt is shown outdoors": [
        {"text": "yellow t-shirt", "type": "CONCEPT"},
        {"text": "outdoors", "type": "PLACE"},
    ],
    BUMPER_PLATES_TOPIC: [{"text": BUMPER_PLATES_ENTITY, "type": "CONCEPT"}],
}
# The served LM's query for each topic's first prompt in that run; it wrote
# the bumper-plates query without "some" on every draw.
RECORDED_FIRST_QUERIES = {
    "snowy outdoor area with stone walls": "snowy outdoor area with stone walls",
    "white coat and blue overalls who": "white coat and blue overalls who",
    "yellow t-shirt is shown outdoors": "yellow t-shirt is shown outdoors",
    BUMPER_PLATES_TOPIC: BUMPER_PLATES_ENTITY,
}


async def test_a_topic_whose_first_query_omits_a_topic_word_keeps_its_example() -> None:
    """The served LM answers one prompt the same way every time, so a query
    that omits a topic word is corrected only when the retry names the
    omission; every topic with entities then keeps its example."""
    predictor_inputs = []

    def predictor(**kwargs):
        predictor_inputs.append((kwargs["topics"], kwargs.get("rejected_queries")))
        if json.loads(kwargs.get("rejected_queries", "[]")):
            return SimpleNamespace(
                query="several large, colorful bumper plates, some with text",
                reasoning="Added the topic word the rejected query left out.",
            )
        return SimpleNamespace(
            query=RECORDED_FIRST_QUERIES[kwargs["topics"]],
            reasoning="Used every supplied entity.",
        )

    async def extract_entities(text: str, tenant_id: str):
        return {
            "query": text,
            "entities": RECORDED_TOPIC_ENTITIES[text],
            "relationships": [],
        }

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    validated_generator = ValidatedEntityQueryGenerator(max_retries=3)
    validated_generator.generate = predictor
    generator.query_generator = validated_generator
    tracker = GenerationTracker(optimizer="routing", target_count=5, floor_count=1)

    examples = await generator.generate(
        sampled_content=RECORDED_ROUTING_SAMPLE,
        target_count=5,
        tenant_id="flywheel_org:production",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [
        (
            example.metadata["_generation_metadata"]["source_topic"],
            example.query,
            example.entities,
            example.metadata["_generation_metadata"]["retry_count"],
        )
        for example in examples
    ] == [
        (
            "snowy outdoor area with stone walls",
            "snowy outdoor area with stone walls",
            RECORDED_TOPIC_ENTITIES["snowy outdoor area with stone walls"],
            0,
        ),
        (
            "white coat and blue overalls who",
            "white coat and blue overalls who",
            RECORDED_TOPIC_ENTITIES["white coat and blue overalls who"],
            0,
        ),
        (
            BUMPER_PLATES_TOPIC,
            "several large, colorful bumper plates, some with text",
            RECORDED_TOPIC_ENTITIES[BUMPER_PLATES_TOPIC],
            1,
        ),
        (
            "yellow t-shirt is shown outdoors",
            "yellow t-shirt is shown outdoors",
            RECORDED_TOPIC_ENTITIES["yellow t-shirt is shown outdoors"],
            0,
        ),
    ]
    metadata = tracker.to_metadata()
    assert (
        metadata["returned_count"],
        metadata["shortfall_count"],
        metadata["dropped_count"],
    ) == (4, 1, 1)
    assert {
        (drop["candidate"], drop["category"]) for drop in metadata["dropped_examples"]
    } == {("grass field under bright stadium lights", "ungrounded_source")}
    assert predictor_inputs == [
        ("snowy outdoor area with stone walls", "[]"),
        ("white coat and blue overalls who", "[]"),
        (BUMPER_PLATES_TOPIC, "[]"),
        (
            BUMPER_PLATES_TOPIC,
            '[{"query": "several large, colorful bumper plates", '
            '"missing_entities": [], "missing_topic_words": ["some"]}]',
        ),
        ("yellow t-shirt is shown outdoors", "[]"),
    ]


STADIUM_TOPIC = "grass field under bright stadium lights"
NO_ENTITIES_REASON = (
    "EntityExtractionGenerator generated 0 unique grounded examples but "
    "target_count=1; source_context=1 unique source texts, 1 without entities"
)


async def test_each_sampled_topic_reaches_the_entity_agent_once_per_request() -> None:
    """A topic's entity labels depend only on its text, so the agent labels
    each topic once per request and a topic without entities is one drop."""
    entity_calls = []

    async def extract_entities(text: str, tenant_id: str):
        entity_calls.append(text)
        return {
            "query": text,
            "entities": RECORDED_TOPIC_ENTITIES[text],
            "relationships": [],
        }

    def predictor(**kwargs):
        if json.loads(kwargs["rejected_queries"]):
            return SimpleNamespace(
                query="several large, colorful bumper plates, some with text",
                reasoning="Added the topic word the rejected query left out.",
            )
        return SimpleNamespace(
            query=RECORDED_FIRST_QUERIES[kwargs["topics"]],
            reasoning="Used every supplied entity.",
        )

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    validated_generator = ValidatedEntityQueryGenerator(max_retries=3)
    validated_generator.generate = predictor
    generator.query_generator = validated_generator
    tracker = GenerationTracker(optimizer="routing", target_count=5, floor_count=1)

    examples = await generator.generate(
        sampled_content=RECORDED_ROUTING_SAMPLE,
        target_count=5,
        tenant_id="flywheel_org:production",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert entity_calls == [
        "snowy outdoor area with stone walls",
        "white coat and blue overalls who",
        BUMPER_PLATES_TOPIC,
        "yellow t-shirt is shown outdoors",
        STADIUM_TOPIC,
    ]
    assert [
        example.metadata["_generation_metadata"]["source_topic"] for example in examples
    ] == [
        "snowy outdoor area with stone walls",
        "white coat and blue overalls who",
        BUMPER_PLATES_TOPIC,
        "yellow t-shirt is shown outdoors",
    ]
    assert tracker.to_metadata() == {
        "requested_count": 5,
        "returned_count": 4,
        "shortfall_count": 1,
        "floor_count": 1,
        "surplus_exhausted": True,
        "dropped_count": 1,
        "dropped_examples": [
            {
                "candidate": STADIUM_TOPIC,
                "reason": NO_ENTITIES_REASON,
                "category": "ungrounded_source",
            }
        ],
    }


async def test_a_topic_redrawn_after_a_rejected_query_reuses_its_entity_labels() -> (
    None
):
    entity_calls = []

    async def extract_entities(text: str, tenant_id: str):
        entity_calls.append((text, tenant_id))
        return await _extract_entities(text, tenant_id)

    class _MissingTopicWordGenerator:
        max_retries = 3

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                query="find TensorFlow machine",
                reasoning="Kept the visible entity and one topic word.",
                _retry_count=0,
                _max_retries=3,
            )

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    query_generator = _MissingTopicWordGenerator()
    generator.query_generator = query_generator
    generator._extract_topic = lambda content, *, saliency: (
        "TensorFlow machine learning"
    )
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(ContentRejection):
        await generator.generate(
            sampled_content=[
                {"description": "ignored"},
                {"description": "ignored again"},
            ],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert entity_calls == [("TensorFlow machine learning", "acme:routing")]
    assert query_generator.calls == 5
    assert [(drop.candidate, drop.category) for drop in tracker.dropped_examples] == [
        ("TensorFlow machine learning", "ungrounded_output")
    ] * 5


async def test_concurrent_requests_label_one_topic_independently() -> None:
    """Two tenants' requests share one generator; each request labels the
    topic with its own tenant's extraction, even when the second starts after
    the first has labelled the same topic text."""
    first_labelled = asyncio.Event()
    second_labelled = asyncio.Event()
    entity_calls = []
    tenant_entities = {
        "acme:first": {"text": "TensorFlow", "type": "TECHNOLOGY"},
        "acme:second": {"text": "install guide", "type": "CONCEPT"},
    }

    async def extract_entities(text: str, tenant_id: str):
        entity_calls.append((text, tenant_id))
        if tenant_id == "acme:first":
            first_labelled.set()
        else:
            second_labelled.set()
        entities = [tenant_entities[tenant_id]] if text == INSTALL else []
        return {"query": text, "entities": entities, "relationships": []}

    async def route_query(query: str, tenant_id: str):
        if tenant_id == "acme:first":
            await asyncio.wait_for(second_labelled.wait(), timeout=2)
        return {"query": query, "routed_to": "video_search_agent", "confidence": 0.73}

    class _TopicQuery:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning="Used the topic.",
                _retry_count=0,
                _max_retries=3,
            )

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    generator.query_generator = _TopicQuery()
    sample = [{"topic": INSTALL}, {"topic": COOKING}]

    async def second_request():
        await asyncio.wait_for(first_labelled.wait(), timeout=2)
        return await generator.generate(
            sampled_content=sample, target_count=1, tenant_id="acme:second"
        )

    first, second = await asyncio.gather(
        generator.generate(
            sampled_content=sample, target_count=1, tenant_id="acme:first"
        ),
        second_request(),
    )

    assert [(example.query, example.entities) for example in first] == [
        (f"find {INSTALL}", [tenant_entities["acme:first"]])
    ]
    assert [(example.query, example.entities) for example in second] == [
        (f"find {INSTALL}", [tenant_entities["acme:second"]])
    ]
    assert entity_calls == [(INSTALL, "acme:first"), (INSTALL, "acme:second")]


async def test_entity_agent_outage_raises_instead_of_dropping_the_topic() -> None:
    entity_calls = []

    async def extract_entities(text: str, tenant_id: str):
        entity_calls.append(text)
        raise ConnectionError("entity agent unreachable")

    generator = RoutingGenerator(
        entity_extractor=extract_entities,
        routing_decider=_route_query,
        optimizer_config=_routing_generator().optimizer_config,
    )
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(
        RuntimeError,
        match=f"^entity extraction failed for source text {INSTALL!r}$",
    ) as error:
        await generator.generate(
            sampled_content=[{"topic": INSTALL}, {"topic": COOKING}],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert type(error.value.__cause__) is ConnectionError
    assert str(error.value.__cause__) == "entity agent unreachable"
    assert entity_calls == [INSTALL]
    assert tracker.dropped_examples == []


async def test_generation_drops_query_missing_topic_content_words() -> None:
    class _MissingTopicContentWordGenerator:
        max_retries = 3

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                query="find TensorFlow machine",
                reasoning="Kept the visible entity and one topic word.",
                _retry_count=0,
                _max_retries=3,
            )

    generator = _routing_generator()
    query_generator = _MissingTopicContentWordGenerator()
    generator.query_generator = query_generator
    generator._extract_topic = lambda content, *, saliency: (
        "TensorFlow machine learning"
    )
    tracker = GenerationTracker(
        optimizer="routing",
        target_count=1,
        floor_count=1,
    )
    expected_reason = (
        "routing query must contain every topic content word longer than 3 chars; "
        "missing=['learning']; topic='TensorFlow machine learning'; "
        "query='find TensorFlow machine'"
    )

    with pytest.raises(ValueError) as error:
        await generator.generate(
            sampled_content=[
                {"description": "ignored"},
                {"description": "ignored again"},
            ],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert query_generator.calls == 5
    assert type(error.value.__cause__) is ContentRejection
    assert error.value.__cause__.category == "ungrounded_output"
    assert str(error.value.__cause__) == expected_reason
    assert [drop.to_dict() for drop in tracker.dropped_examples] == [
        {
            "candidate": "TensorFlow machine learning",
            "reason": expected_reason,
            "category": "ungrounded_output",
        },
        {
            "candidate": "TensorFlow machine learning",
            "reason": expected_reason,
            "category": "ungrounded_output",
        },
        {
            "candidate": "TensorFlow machine learning",
            "reason": expected_reason,
            "category": "ungrounded_output",
        },
        {
            "candidate": "TensorFlow machine learning",
            "reason": expected_reason,
            "category": "ungrounded_output",
        },
        {
            "candidate": "TensorFlow machine learning",
            "reason": expected_reason,
            "category": "ungrounded_output",
        },
    ]
    assert tracker.to_metadata() == {
        "requested_count": 1,
        "returned_count": 0,
        "shortfall_count": 1,
        "floor_count": 1,
        "surplus_exhausted": True,
        "dropped_count": 5,
        "dropped_examples": [
            {
                "candidate": "TensorFlow machine learning",
                "reason": expected_reason,
                "category": "ungrounded_output",
            },
            {
                "candidate": "TensorFlow machine learning",
                "reason": expected_reason,
                "category": "ungrounded_output",
            },
            {
                "candidate": "TensorFlow machine learning",
                "reason": expected_reason,
                "category": "ungrounded_output",
            },
            {
                "candidate": "TensorFlow machine learning",
                "reason": expected_reason,
                "category": "ungrounded_output",
            },
            {
                "candidate": "TensorFlow machine learning",
                "reason": expected_reason,
                "category": "ungrounded_output",
            },
        ],
    }


async def test_generation_metadata_matches_canonical_contract() -> None:
    class _MarkedGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query="find machine learning about TensorFlow",
                reasoning="Used the supplied entity.",
                _retry_count=1,
                _max_retries=3,
            )

    generator = _routing_generator()
    generator.query_generator = _MarkedGenerator()

    query, metadata = await generator._generate_entity_query(
        [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
        "machine learning",
    )

    assert query == "find machine learning about TensorFlow"
    assert metadata == {
        "_generation_metadata": {
            "retry_count": 1,
            "max_retries": 3,
            "reasoning": "Used the supplied entity.",
            "source_topic": "machine learning",
        }
    }


async def test_routing_passes_entity_texts_and_types_as_structured_sequences() -> None:
    class _CapturingGenerator:
        max_retries = 3

        def __init__(self):
            self.inputs = []

        def __call__(self, **kwargs):
            self.inputs.append(kwargs)
            return SimpleNamespace(
                query="find Washington, D.C. reports from Meta AI",
                reasoning="Used both complete entities.",
                _retry_count=0,
                _max_retries=3,
            )

    query_generator = _CapturingGenerator()
    generator = _routing_generator()
    generator.query_generator = query_generator

    query, _ = await generator._generate_entity_query(
        [
            {"text": "Washington, D.C.", "type": "PLACE"},
            {"text": "Meta AI", "type": "ORGANIZATION"},
        ],
        "policy",
    )

    assert query == "find Washington, D.C. reports from Meta AI"
    assert query_generator.inputs == [
        {
            "topics": "policy",
            "entities": ["Washington, D.C.", "Meta AI"],
            "entity_types": ["PLACE", "ORGANIZATION"],
        }
    ]


@pytest.mark.parametrize(
    ("output", "invalid_field"),
    [
        pytest.param(
            {
                "reasoning": "Used the supplied entity.",
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "query",
            id="missing-query",
        ),
        pytest.param(
            {
                "query": 17,
                "reasoning": "Used the supplied entity.",
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "query",
            id="non-string-query",
        ),
        pytest.param(
            {
                "query": "   ",
                "reasoning": "Used the supplied entity.",
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "query",
            id="blank-query",
        ),
        pytest.param(
            {
                "query": "find TensorFlow tutorials",
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "reasoning",
            id="missing-reasoning",
        ),
        pytest.param(
            {
                "query": "find TensorFlow tutorials",
                "reasoning": 17,
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "reasoning",
            id="non-string-reasoning",
        ),
        pytest.param(
            {
                "query": "find TensorFlow tutorials",
                "reasoning": "   ",
                "_retry_count": 0,
                "_max_retries": 3,
            },
            "reasoning",
            id="blank-reasoning",
        ),
    ],
)
async def test_query_generation_rejects_malformed_boundary_output(
    output: dict[str, object],
    invalid_field: str,
) -> None:
    class _MalformedGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(**output)

    generator = _routing_generator()
    generator.query_generator = _MalformedGenerator()

    with pytest.raises(
        ValueError,
        match=(
            "Failed to generate valid entity query after 3 retries: "
            f"query generator returned {invalid_field} that is not a non-empty string"
        ),
    ):
        await generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "machine learning",
        )


async def test_query_generation_rejects_empty_entities() -> None:
    generator = _routing_generator()

    with pytest.raises(
        ValueError,
        match="^entities must contain at least one item$",
    ):
        await generator._generate_entity_query([], "machine learning")


async def test_query_generation_keeps_event_loop_responsive() -> None:
    release = threading.Event()

    class _BlockingGenerator:
        max_retries = 3

        def __init__(self):
            self.released_by_event_loop = False

        def __call__(self, **kwargs):
            self.released_by_event_loop = release.wait(timeout=0.2)
            return SimpleNamespace(
                query="find TensorFlow",
                reasoning="Used exact entity.",
                _retry_count=0,
                _max_retries=3,
            )

    query_generator = _BlockingGenerator()
    generator = _routing_generator()
    generator.query_generator = query_generator

    async def release_generator():
        await asyncio.sleep(0)
        release.set()

    result, _ = await asyncio.gather(
        generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "machine learning",
        ),
        release_generator(),
    )

    assert query_generator.released_by_event_loop is True
    assert result[0] == "find TensorFlow"


async def test_query_generation_boundary_failure_raises_with_context() -> None:
    class _UnavailableGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            raise TimeoutError("teacher LM timed out")

    generator = _routing_generator()
    generator.query_generator = _UnavailableGenerator()

    with pytest.raises(
        RuntimeError,
        match="^entity query generation failed for entities: TensorFlow$",
    ) as error:
        await generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "machine learning",
        )

    assert isinstance(error.value.__cause__, TimeoutError)
    assert str(error.value.__cause__) == "teacher LM timed out"


async def test_concurrent_validated_dspy_boundaries_keep_inputs_separate() -> None:
    worker_barrier = threading.Barrier(2)
    boundary_inputs = []

    class _ConcurrentBoundary:
        def __call__(self, **kwargs):
            worker_barrier.wait(timeout=1)
            boundary_inputs.append(kwargs)
            entity_text = " ".join(json.loads(kwargs["entities"]))
            return SimpleNamespace(
                query=f"find {entity_text} for machine learning",
                reasoning=f"Used {entity_text}.",
            )

    generator = _routing_generator()
    validated_generator = ValidatedEntityQueryGenerator(max_retries=3)
    validated_generator.generate = _ConcurrentBoundary()
    generator.query_generator = validated_generator

    pytorch, tensorflow = await asyncio.gather(
        generator._generate_entity_query(
            [{"text": "PyTorch", "type": "TECHNOLOGY"}],
            "machine learning",
        ),
        generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "machine learning",
        ),
    )

    assert pytorch[0] == "find PyTorch for machine learning"
    assert tensorflow[0] == "find TensorFlow for machine learning"
    assert sorted(boundary_inputs, key=lambda item: item["entities"]) == [
        {
            "topics": "machine learning",
            "topic_words": '["machine", "learning"]',
            "entities": '["PyTorch"]',
            "entity_types": '["TECHNOLOGY"]',
            "rejected_queries": "[]",
        },
        {
            "topics": "machine learning",
            "topic_words": '["machine", "learning"]',
            "entities": '["TensorFlow"]',
            "entity_types": '["TECHNOLOGY"]',
            "rejected_queries": "[]",
        },
    ]


async def test_concurrent_retries_feed_back_only_their_own_rejected_query() -> None:
    first_attempts = threading.Barrier(2)
    boundary_inputs = []
    inputs_lock = threading.Lock()

    def predictor(**kwargs):
        entity = json.loads(kwargs["entities"])[0]
        with inputs_lock:
            boundary_inputs.append(kwargs)
        if kwargs["rejected_queries"] == "[]":
            first_attempts.wait(timeout=1)
            return SimpleNamespace(query=f"find {entity}", reasoning="First draft.")
        return SimpleNamespace(
            query=f"find {entity} for machine learning",
            reasoning="Added the topic words.",
        )

    generator = _routing_generator()
    validated_generator = ValidatedEntityQueryGenerator(max_retries=3)
    validated_generator.generate = predictor
    generator.query_generator = validated_generator

    pytorch, tensorflow = await asyncio.gather(
        generator._generate_entity_query(
            [{"text": "PyTorch", "type": "TECHNOLOGY"}], "machine learning"
        ),
        generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}], "machine learning"
        ),
    )

    assert pytorch[0] == "find PyTorch for machine learning"
    assert tensorflow[0] == "find TensorFlow for machine learning"
    assert sorted(
        (inputs["entities"], inputs["rejected_queries"]) for inputs in boundary_inputs
    ) == [
        ('["PyTorch"]', "[]"),
        (
            '["PyTorch"]',
            '[{"query": "find PyTorch", "missing_entities": [], '
            '"missing_topic_words": ["machine", "learning"]}]',
        ),
        ('["TensorFlow"]', "[]"),
        (
            '["TensorFlow"]',
            '[{"query": "find TensorFlow", "missing_entities": [], '
            '"missing_topic_words": ["machine", "learning"]}]',
        ),
    ]


async def test_lm_failure_during_a_feedback_retry_raises_instead_of_dropping() -> None:
    calls = []

    def predictor(**kwargs):
        calls.append(kwargs["rejected_queries"])
        if kwargs["rejected_queries"] != "[]":
            raise TimeoutError("primary LM timed out")
        return SimpleNamespace(query="find PyTorch", reasoning="First draft.")

    generator = _routing_generator()
    validated_generator = ValidatedEntityQueryGenerator(max_retries=3)
    validated_generator.generate = predictor
    generator.query_generator = validated_generator
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(
        RuntimeError,
        match="^entity query generation failed for entities: PyTorch$",
    ) as error:
        await generator.generate(
            sampled_content=[
                {"description": "PyTorch machine learning"},
                {"description": "unrelated garden footage"},
            ],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert type(error.value.__cause__) is TimeoutError
    assert str(error.value.__cause__) == "primary LM timed out"
    assert calls == [
        "[]",
        '[{"query": "find PyTorch", "missing_entities": [], '
        '"missing_topic_words": ["machine", "learning"]}]',
    ]
    assert tracker.dropped_examples == []


def test_query_generator_cold_build_constructs_once_under_thread_contention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = threading.Barrier(2)
    second_build_started = threading.Event()
    build_count = 0
    count_lock = threading.Lock()

    class _BlockingValidatedGenerator:
        def __init__(self, max_retries: int):
            nonlocal build_count
            with count_lock:
                build_count += 1
                current_count = build_count
            self.max_retries = max_retries
            if current_count == 1:
                second_build_started.wait(timeout=0.2)
            else:
                second_build_started.set()

    monkeypatch.setattr(
        "cogniverse_synthetic.dspy_modules.ValidatedEntityQueryGenerator",
        _BlockingValidatedGenerator,
    )
    generator = _routing_generator()

    def get_query_generator():
        start.wait(timeout=1)
        return generator._get_query_generator()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(get_query_generator) for _ in range(2)]
        results = [future.result(timeout=1) for future in futures]

    assert build_count == 1
    assert results[0] is results[1]


async def test_query_generation_validation_exhaustion_is_a_value_error() -> None:
    class _ExhaustedGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            raise EntityQueryValidationError(
                "Entity query validation failed after 3 attempts for entities: "
                "TensorFlow"
            )

    generator = _routing_generator()
    generator.query_generator = _ExhaustedGenerator()

    with pytest.raises(
        ValueError,
        match=(
            "^Failed to generate valid entity query after 3 retries: Entity query "
            "validation failed after 3 attempts for entities: TensorFlow$"
        ),
    ) as error:
        await generator._generate_entity_query(
            [{"text": "TensorFlow", "type": "TECHNOLOGY"}],
            "machine learning",
        )

    assert type(error.value.__cause__) is EntityQueryValidationError


async def test_generation_drops_candidate_when_query_validation_is_exhausted() -> None:
    class _ExhaustThenSucceed:
        max_retries = 3

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise EntityQueryValidationError(
                    "Entity query validation failed after 3 attempts for entities: "
                    "TensorFlow"
                )
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning="Used the supplied entity.",
                _retry_count=0,
                _max_retries=3,
            )

    query_generator = _ExhaustThenSucceed()
    generator = _routing_generator()
    generator.query_generator = query_generator
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    examples = await generator.generate(
        sampled_content=[{"topic": "TensorFlow"}, _second_routing_sample()],
        target_count=1,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert [example.query for example in examples] == [
        f"find {examples[0].metadata['_generation_metadata']['source_topic']}"
    ]
    assert query_generator.calls == 2
    assert tracker.returned_count == 1
    assert len(tracker.dropped_examples) == 1
    assert [drop.candidate for drop in tracker.dropped_examples] == ["TensorFlow"]
    assert tracker.dropped_examples[0].reason == (
        "Failed to generate valid entity query after 3 retries: Entity query "
        "validation failed after 3 attempts for entities: TensorFlow"
    )
    assert tracker.dropped_examples[0].category == "ungrounded_output"


async def test_generation_drops_candidate_when_labeler_yields_no_example() -> None:
    generator = _routing_generator()
    real_generate = generator.entity_labeler.generate
    labeler_inputs = []

    async def label_entities(sampled_content, target_count, tenant_id):
        labeler_inputs.append(sampled_content)
        return await real_generate(
            sampled_content=sampled_content,
            target_count=target_count,
            tenant_id=tenant_id,
        )

    generator.entity_labeler.generate = label_entities

    class _Generator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query=f"find {kwargs['topics']}",
                reasoning="Used the supplied entity.",
                _retry_count=0,
                _max_retries=3,
            )

    generator.query_generator = _Generator()
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    examples = await generator.generate(
        sampled_content=[{"topic": "blank frame"}, {"topic": "TensorFlow"}],
        target_count=1,
        tenant_id="acme:routing",
        generation_tracker=tracker,
        generation_floor_count=1,
    )

    assert labeler_inputs == [[{"topic": "blank frame"}], [{"topic": "TensorFlow"}]]
    assert [example.query for example in examples] == ["find TensorFlow"]
    assert tracker.returned_count == 1
    assert [
        (drop.candidate, drop.reason, drop.category)
        for drop in tracker.dropped_examples
    ] == [
        (
            "blank frame",
            "EntityExtractionGenerator generated 0 unique grounded examples "
            "but target_count=1; source_context=1 unique source texts, "
            "1 without entities",
            "ungrounded_source",
        )
    ]


async def test_generation_still_raises_when_query_generator_is_unavailable() -> None:
    class _UnavailableGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            raise TimeoutError("teacher LM timed out")

    generator = _routing_generator()
    generator.query_generator = _UnavailableGenerator()
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(
        RuntimeError,
        match="^entity query generation failed for entities: TensorFlow$",
    ) as error:
        await generator.generate(
            sampled_content=[{"topic": "TensorFlow"}, _second_routing_sample()],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert type(error.value.__cause__) is TimeoutError
    assert tracker.dropped_examples == []


def test_to_example_collapses_repeated_relationship_triples() -> None:
    """An exactly-repeated triple collapses to one, mirroring entity handling.

    The entity loop already skips an exact duplicate text/type pair, so a
    teacher LM that restates the same relationship must not produce a second
    identical triple. ``_validate_training_item`` rejects duplicates outright,
    so passing them through fails the whole approval batch.
    """
    text = "Marie Curie isolated radium at the Sorbonne."
    example = EntityExtractionGenerator._to_example(
        text,
        {
            "query": text,
            "entities": [
                {"text": "Marie Curie", "type": "PERSON"},
                {"text": "radium", "type": "CONCEPT"},
                {"text": "Sorbonne", "type": "ORGANIZATION"},
            ],
            "relationships": [
                {
                    "subject": "Marie Curie",
                    "relation": "isolated",
                    "object": "radium",
                },
                {
                    "subject": "Marie Curie",
                    "relation": "isolated",
                    "object": "radium",
                },
                {
                    "subject": "Marie Curie",
                    "relation": "worked_at",
                    "object": "Sorbonne",
                },
            ],
        },
    )

    assert example.query == text
    assert set(example.model_dump()) == {"query", "entities", "relationships"}
    assert example.entities == [
        {"text": "Marie Curie", "type": "PERSON"},
        {"text": "radium", "type": "CONCEPT"},
        {"text": "Sorbonne", "type": "ORGANIZATION"},
    ]
    assert example.relationships == [
        {"source": "Marie Curie", "target": "radium", "type": "isolated"},
        {"source": "Marie Curie", "target": "Sorbonne", "type": "worked_at"},
    ]


def test_to_example_keeps_distinct_relations_between_one_entity_pair() -> None:
    """Same endpoints under a different relation are separate facts."""
    text = "Marie Curie studied at the Sorbonne and later taught at the Sorbonne."
    example = EntityExtractionGenerator._to_example(
        text,
        {
            "query": text,
            "entities": [
                {"text": "Marie Curie", "type": "PERSON"},
                {"text": "Sorbonne", "type": "ORGANIZATION"},
            ],
            "relationships": [
                {
                    "subject": "Marie Curie",
                    "relation": "studied_at",
                    "object": "Sorbonne",
                },
                {
                    "subject": "Marie Curie",
                    "relation": "taught_at",
                    "object": "Sorbonne",
                },
            ],
        },
    )

    assert example.relationships == [
        {"source": "Marie Curie", "target": "Sorbonne", "type": "studied_at"},
        {"source": "Marie Curie", "target": "Sorbonne", "type": "taught_at"},
    ]


def test_canonicalized_relationships_follow_the_kept_entity_spelling() -> None:
    """Endpoints repoint at the spelling _canonicalize_entities kept.

    Entity canonicalization collapses case variants and keeps the first
    spelling, so a relationship naming a dropped variant would reference an
    entity the item no longer carries. ``_validate_entities`` rejects that,
    which fails the whole approval batch.
    """
    entities = [
        {"text": "Sorbonne", "type": "ORGANIZATION"},
        {"text": "sorbonne", "type": "ORGANIZATION"},
        {"text": "Marie Curie", "type": "PERSON"},
    ]
    canonical_entities = RoutingGenerator._canonicalize_entities(entities)
    canonical_relationships = RoutingGenerator._canonicalize_relationships(
        [{"source": "Marie Curie", "target": "sorbonne", "type": "taught_at"}],
        canonical_entities,
    )

    assert canonical_relationships == [
        {"source": "Marie Curie", "target": "Sorbonne", "type": "taught_at"}
    ]
    _validate_entities(
        {
            "entities": canonical_entities,
            "entity_types": "ORGANIZATION,PERSON",
            "relationships": canonical_relationships,
        },
        "routing_item",
    )


def test_canonicalized_relationships_collapse_triples_made_equal() -> None:
    """Repointing can make two triples identical; keep one."""
    canonical_entities = RoutingGenerator._canonicalize_entities(
        [
            {"text": "Sorbonne", "type": "ORGANIZATION"},
            {"text": "sorbonne", "type": "ORGANIZATION"},
            {"text": "Marie Curie", "type": "PERSON"},
        ]
    )
    canonical_relationships = RoutingGenerator._canonicalize_relationships(
        [
            {"source": "Marie Curie", "target": "Sorbonne", "type": "taught_at"},
            {"source": "Marie Curie", "target": "sorbonne", "type": "taught_at"},
        ],
        canonical_entities,
    )

    assert canonical_relationships == [
        {"source": "Marie Curie", "target": "Sorbonne", "type": "taught_at"}
    ]


def test_canonicalized_relationships_reject_an_unknown_endpoint() -> None:
    """An endpoint naming no canonical entity is an upstream defect."""
    canonical_entities = RoutingGenerator._canonicalize_entities(
        [{"text": "Marie Curie", "type": "PERSON"}]
    )

    with pytest.raises(ValueError) as error:
        RoutingGenerator._canonicalize_relationships(
            [{"source": "Marie Curie", "target": "Sorbonne", "type": "taught_at"}],
            canonical_entities,
        )

    assert str(error.value) == (
        "relationships[0].target 'Sorbonne' is absent from the canonical entities"
    )


async def test_drop_categories_name_the_deliberate_content_rejection() -> None:
    """A query the model leaves ungrounded is recorded under its own category."""

    class _MissingTopicContentWordGenerator:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query="find TensorFlow machine",
                reasoning="Kept the visible entity and one topic word.",
                _retry_count=0,
                _max_retries=3,
            )

    generator = _routing_generator()
    generator.query_generator = _MissingTopicContentWordGenerator()
    generator._extract_topic = lambda content, *, saliency: (
        "TensorFlow machine learning"
    )
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(ContentRejection) as error:
        await generator.generate(
            sampled_content=[
                {"description": "ignored"},
                {"description": "ignored again"},
            ],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert error.value.category == "ungrounded_source"
    assert type(error.value.__cause__) is ContentRejection
    assert error.value.__cause__.category == "ungrounded_output"
    assert [drop.category for drop in tracker.dropped_examples] == [
        "ungrounded_output"
    ] * 5
    assert [drop["category"] for drop in tracker.to_metadata()["dropped_examples"]] == [
        "ungrounded_output"
    ] * 5


async def test_unanticipated_exception_is_recorded_as_unexpected_error() -> None:
    """An exception the generator never declared is never a content rejection."""

    class _SourceQueryGeneratorForCategory:
        max_retries = 3

        def __call__(self, **kwargs):
            return SimpleNamespace(
                query="find TensorFlow in the sampled clip",
                reasoning="Grounded in the sampled entity.",
                _retry_count=0,
                _max_retries=3,
            )

    def _defective_canonicalize(relationships, entities):
        raise ValueError("canonicalization defect")

    generator = _routing_generator()
    generator.query_generator = _SourceQueryGeneratorForCategory()
    generator._extract_topic = lambda content, *, saliency: "TensorFlow"
    generator._canonicalize_relationships = _defective_canonicalize
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(ContentRejection) as error:
        await generator.generate(
            sampled_content=[
                {"description": "ignored"},
                {"description": "ignored again"},
            ],
            target_count=1,
            tenant_id="acme:routing",
            generation_tracker=tracker,
            generation_floor_count=1,
        )

    assert type(error.value.__cause__) is ValueError
    assert str(error.value.__cause__) == "canonicalization defect"
    assert [
        (drop.candidate, drop.reason, drop.category)
        for drop in tracker.dropped_examples
    ] == [("TensorFlow", "canonicalization defect", "unexpected_error")]


def test_content_drop_categories_exclude_the_unexpected_category() -> None:
    """The vocabulary a consumer may treat as a deliberate rejection is bound."""
    assert CONTENT_DROP_CATEGORIES == frozenset(
        {
            "duplicate_label",
            "invalid_label",
            "ungrounded_output",
            "ungrounded_source",
        }
    )
    assert UNEXPECTED_DROP_CATEGORY == "unexpected_error"
    assert DROP_CATEGORIES == CONTENT_DROP_CATEGORIES | {UNEXPECTED_DROP_CATEGORY}


def test_record_drop_refuses_a_category_outside_the_vocabulary() -> None:
    """A typo is refused at the recording site, not stored as a new value."""
    tracker = GenerationTracker(optimizer="routing", target_count=1, floor_count=1)

    with pytest.raises(ValueError) as error:
        tracker.record_drop("candidate", "reason", category="ungrounded_ouput")

    assert str(error.value) == (
        "drop category must be one of ['duplicate_label', 'invalid_label', "
        "'unexpected_error', 'ungrounded_output', 'ungrounded_source']; "
        "got 'ungrounded_ouput'"
    )
    assert tracker.dropped_examples == []


def test_content_rejection_refuses_the_unexpected_category() -> None:
    """A rejection cannot declare itself the category reserved for failures."""
    with pytest.raises(ValueError) as error:
        ContentRejection("unexpected_error", "not a deliberate rejection")

    assert str(error.value) == (
        "ContentRejection category must be one of ['duplicate_label', "
        "'invalid_label', 'ungrounded_output', 'ungrounded_source']; "
        "got 'unexpected_error'"
    )
