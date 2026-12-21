"""Integration test: full SyntheticDataService dispatch for the
query_enhancement optimizer.

This exercises the request -> registry -> service -> production agent ->
generator -> response flow and asserts the produced examples satisfy the
(query -> enhanced_query) contract consumed by query-enhancement optimization.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest

from cogniverse_agents.query_enhancement_agent import (
    QueryEnhancementAgent,
    QueryEnhancementDeps,
    QueryEnhancementInput,
)
from cogniverse_core.registries.schema_registry import SchemaRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.unified_config import (
    BackendConfig,
    BackendProfileConfig,
)
from cogniverse_synthetic.generators import QueryEnhancementGenerator
from cogniverse_synthetic.grounding import source_term_keys, term_is_grounded
from cogniverse_synthetic.schemas import (
    QueryEnhancementExampleSchema,
    SyntheticDataRequest,
)
from cogniverse_synthetic.service import SyntheticDataService
from cogniverse_vespa._vespa_factory import make_vespa_app
from cogniverse_vespa.backend import VespaBackend
from tests.agents.unit._recording_telemetry import RecordingTelemetryManager
from tests.utils.synthetic_config import video_synthetic_generator_config
from tests.utils.vespa_test_helpers import make_config_manager

pytestmark = [pytest.mark.integration, pytest.mark.local_only]


@pytest.fixture(scope="module")
def qe_service(shared_vespa):
    tenant_id = f"synquery{uuid.uuid4().hex[:8]}:media"
    profile_name = "video_embeddinggemma2_sv_chunk_30s"
    title = "transformer attention mechanism"
    description = "encoder decoder architecture improves context windows"
    config_manager = make_config_manager(shared_vespa)
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    backend_config = BackendConfig(
        backend_type="vespa",
        url="http://localhost",
        port=shared_vespa["http_port"],
        tenant_id=tenant_id,
        profiles={
            profile_name: BackendProfileConfig(
                profile_name=profile_name,
                type="video",
                schema_name=profile_name,
                embedding_type="single_vector",
            )
        },
    )
    backend = VespaBackend(
        backend_config=backend_config,
        schema_loader=schema_loader,
        config_manager=config_manager,
    )
    backend.initialize({"tenant_id": tenant_id})
    registry = SchemaRegistry(
        config_manager=config_manager,
        backend=backend,
        schema_loader=schema_loader,
    )
    backend.schema_registry = registry
    backend.schema_manager._schema_registry = registry
    schema = registry.deploy_schema(
        tenant_id=tenant_id,
        base_schema_name=profile_name,
    )
    feed = make_vespa_app(
        url="http://localhost",
        port=shared_vespa["http_port"],
    ).feed_data_point(
        schema=schema,
        data_id="transformer-attention-segment",
        fields={
            "video_id": "transformer-attention",
            "video_title": title,
            "source_url": "http://example.test/transformer-attention",
            "segment_id": 0,
            "segment_description": description,
            "start_time": 0.0,
            "end_time": 8.0,
        },
    )
    assert feed.is_successful(), feed.json
    feed = make_vespa_app(
        url="http://localhost",
        port=shared_vespa["http_port"],
    ).feed_data_point(
        schema=schema,
        data_id="radium-discovery-segment",
        fields={
            "video_id": "radium-discovery",
            "video_title": "radium discovery",
            "source_url": "http://example.test/radium-discovery",
            "segment_id": 1,
            "segment_description": "chemistry isolation laboratory",
            "start_time": 8.0,
            "end_time": 16.0,
        },
    )
    assert feed.is_successful(), feed.json

    for _ in range(20):
        indexed = backend.query_metadata_documents(
            schema=schema,
            yql=f"select * from sources {schema} where true limit 2",
            hits=2,
        )
        if len(indexed) == 2:
            assert {item["video_id"] for item in indexed} == {
                "transformer-attention",
                "radium-discovery",
            }
            indexed_by_id = {item["video_id"]: item for item in indexed}
            assert indexed_by_id["transformer-attention"]["video_title"] == title
            assert (
                indexed_by_id["transformer-attention"]["segment_description"]
                == description
            )
            assert indexed_by_id["radium-discovery"]["video_title"] == (
                "radium discovery"
            )
            break
        time.sleep(0.5)
    else:
        pytest.fail("Transformer source document was not indexed by Vespa")

    config_manager.set_backend_config(backend_config)

    enhancement_agent = QueryEnhancementAgent(deps=QueryEnhancementDeps())
    enhancement_agent.bind_config_manager(config_manager)
    enhancement_agent.telemetry_manager = RecordingTelemetryManager()
    enhancement_agent.dspy_module.enhancer = (
        lambda query, source_text, grounding_context="": dspy.Prediction(
            enhanced_query=f"{query} encoder decoder architecture",
            expansion_terms="encoder, decoder, architecture",
            synonyms="",
            context="",
            confidence="0.91",
            reasoning="Production enhancement preserved the exact source terms.",
        )
    )

    async def enhance_query(query: str, request_tenant_id: str, source_text: str):
        assert request_tenant_id == tenant_id
        return await enhancement_agent.process(
            QueryEnhancementInput(
                query=query,
                source_text=source_text,
                tenant_id=request_tenant_id,
            )
        )

    agents_config = json.loads(Path("configs/config.json").read_text())["agents"]
    service = SyntheticDataService(
        backend_resolver=lambda: backend,
        generator_config=video_synthetic_generator_config(tenant_id),
        backend_config=backend_config,
        agents_config=agents_config,
        query_enhancer=enhance_query,
        config_manager=config_manager,
    )
    try:
        yield SimpleNamespace(
            service=service,
            tenant_id=tenant_id,
            profile_name=profile_name,
            title=title,
            description=description,
            expected_query="encoder decoder architecture improves context windows",
            source_text=f"{title}\n{description}",
            expansion_terms=["encoder", "decoder", "architecture"],
            agents_config=agents_config,
        )
    finally:
        backend.close()


@pytest.mark.asyncio
async def test_service_generates_query_enhancement_examples(qe_service):
    request = SyntheticDataRequest(
        tenant_id=qe_service.tenant_id,
        optimizer="query_enhancement",
        count=5,
        vespa_sample_size=2,
        max_profiles=1,
    )
    response = await qe_service.service.generate(request)

    assert response.optimizer == "query_enhancement"
    assert response.schema_name == QueryEnhancementExampleSchema.__name__
    assert response.count == 5
    assert len(response.data) == 5
    assert response.selected_profiles == [qe_service.profile_name]
    assert response.metadata["sampled_content_count"] == 2
    assert response.metadata["generation"] == {
        "requested_count": 5,
        "returned_count": 5,
        "shortfall_count": 0,
        "floor_count": 1,
        "surplus_exhausted": False,
        "dropped_count": 0,
        "dropped_examples": [],
    }

    possible_queries = {
        qe_service.expected_query,
        f"find {qe_service.expected_query}",
        f"show me {qe_service.expected_query}",
        f"{qe_service.expected_query} tutorial",
        f"explain {qe_service.expected_query}",
    }
    assert [item["query"] for item in response.data] == [
        qe_service.expected_query,
        f"find {qe_service.expected_query}",
        f"show me {qe_service.expected_query}",
        f"{qe_service.expected_query} tutorial",
        f"explain {qe_service.expected_query}",
    ]

    for item in response.data:
        assert item["query"] in possible_queries
        assert item["enhanced_query"] == (
            f"{item['query']} {' '.join(qe_service.expansion_terms)}"
        )
        assert item["expansion_terms"] == qe_service.expansion_terms
        assert item["synonyms"] == []
        assert item["context"] == qe_service.profile_name
        assert "confidence" not in item
        assert item["reasoning"] == (
            "Production enhancement preserved the exact source terms."
        )


@pytest.mark.asyncio
async def test_service_reports_dropped_candidate_reason_in_metadata_and_logs(
    qe_service,
    caplog,
):
    calls = []

    async def flaky_enhancement(query: str, tenant_id: str, source_text: str):
        calls.append((query, tenant_id, source_text))
        if len(calls) == 1:
            raise ValueError("first candidate rejected")
        return {
            "original_query": query,
            "enhanced_query": f"{query} encoder",
            "expansion_terms": ["encoder"],
            "synonyms": [],
            "reasoning": "Production enhancement returned a grounded term.",
        }

    service = SyntheticDataService(
        backend_resolver=lambda: qe_service.service.resolve_backend(),
        generator_config=qe_service.service.generator_config,
        backend_config=qe_service.service.backend_config,
        agents_config=qe_service.agents_config,
        query_enhancer=flaky_enhancement,
        config_manager=qe_service.service.config_manager,
    )
    request = SyntheticDataRequest(
        tenant_id=qe_service.tenant_id,
        optimizer="query_enhancement",
        count=6,
        vespa_sample_size=2,
        max_profiles=1,
    )

    with caplog.at_level(
        logging.WARNING, logger="cogniverse_synthetic.generators.base"
    ):
        with pytest.raises(RuntimeError) as error:
            await service.generate(request)

    assert str(error.value) == (
        "query_enhancement optimizer callback query_enhancer failed for "
        f"tenant={qe_service.tenant_id!r} query={qe_service.expected_query!r}"
    )
    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "first candidate rejected"
    assert calls == [
        (
            qe_service.expected_query,
            qe_service.tenant_id,
            f"{qe_service.description}\n{qe_service.title}",
        )
    ]
    assert not any(
        record.name == "cogniverse_synthetic.generators.base"
        for record in caplog.records
    )


@pytest.mark.requires_lm
@pytest.mark.asyncio
async def test_real_lm_query_agent_labels_grounded_terms(
    qe_service,
    ensure_served_llms,
    dspy_test_lm,
):
    _ = ensure_served_llms
    agent = QueryEnhancementAgent(deps=QueryEnhancementDeps())
    agent.bind_config_manager(qe_service.service.config_manager)
    agent.telemetry_manager = RecordingTelemetryManager()

    async def enhance_query(query, tenant_id, source_text):
        return await agent.process(
            QueryEnhancementInput(
                query=query,
                source_text=source_text,
                tenant_id=tenant_id,
            )
        )

    service = SyntheticDataService(
        backend_resolver=lambda: qe_service.service.resolve_backend(),
        generator_config=qe_service.service.generator_config,
        backend_config=qe_service.service.backend_config,
        agents_config=qe_service.agents_config,
        query_enhancer=enhance_query,
        config_manager=qe_service.service.config_manager,
    )
    with dspy.context(lm=dspy_test_lm):
        response = await service.generate(
            SyntheticDataRequest(
                tenant_id=qe_service.tenant_id,
                optimizer="query_enhancement",
                count=1,
                vespa_sample_size=2,
                max_profiles=1,
            )
        )

    assert response.optimizer == "query_enhancement"
    assert response.schema_name == QueryEnhancementExampleSchema.__name__
    assert response.count == 1
    assert len(response.data) == 1
    assert response.selected_profiles == [qe_service.profile_name]
    assert response.metadata["sampled_content_count"] == 2
    assert response.metadata["generation"] == {
        "requested_count": 1,
        "returned_count": 1,
        "shortfall_count": 0,
        "floor_count": 1,
        "surplus_exhausted": False,
        "dropped_count": 0,
        "dropped_examples": [],
    }

    item = response.data[0]
    keys = source_term_keys(qe_service.source_text)
    assert item["query"] == qe_service.expected_query
    assert item["enhanced_query"] != item["query"]
    assert item["context"] == qe_service.profile_name
    assert all(term_is_grounded(term, keys) for term in item["expansion_terms"])
    assert all(isinstance(s, str) and s.strip() for s in item["synonyms"])
    assert item["reasoning"].strip() == item["reasoning"]


@pytest.mark.asyncio
async def test_generator_keeps_expansion_terms_with_their_source_item():
    async def enhance_query(query: str, tenant_id: str, source_text: str):
        assert tenant_id == "acme:synthetic"
        terms = (
            ["encoder", "decoder", "architecture"]
            if "encoder decoder architecture" in query
            else ["chemistry", "isolation", "laboratory"]
        )
        return {
            "original_query": query,
            "enhanced_query": f"{query} {' '.join(terms)}",
            "expansion_terms": terms,
            "synonyms": [],
            "reasoning": "Production enhancement returned exact grounded terms.",
        }

    generator = QueryEnhancementGenerator(query_enhancer=enhance_query)
    sampled = [
        {
            "title": "transformer attention",
            "description": "encoder decoder architecture",
            "content_type": "video",
        },
        {
            "title": "radium discovery",
            "description": "chemistry isolation laboratory",
            "content_type": "document",
        },
    ]
    examples = await generator.generate(
        sampled_content=sampled,
        target_count=10,
        tenant_id="acme:synthetic",
    )

    assert len(examples) == 10
    assert len({example.query for example in examples}) == 10
    expected_terms = {
        "encoder decoder architecture": {
            "terms": ["encoder", "decoder", "architecture"],
            "context": "video",
            "unrelated": {"chemistry", "isolation", "laboratory"},
        },
        "chemistry isolation laboratory": {
            "terms": ["chemistry", "isolation", "laboratory"],
            "context": "document",
            "unrelated": {"encoder", "decoder", "architecture"},
        },
    }
    for ex in examples:
        matched_topics = [
            topic
            for topic in expected_terms
            if ex.query
            in {
                topic,
                f"find {topic}",
                f"show me {topic}",
                f"{topic} tutorial",
                f"explain {topic}",
            }
        ]
        assert len(matched_topics) == 1
        topic = matched_topics[0]
        expected = expected_terms[topic]
        assert ex.expansion_terms == expected["terms"]
        assert ex.enhanced_query == f"{ex.query} {' '.join(expected['terms'])}"
        assert set(ex.expansion_terms).isdisjoint(expected["unrelated"])
        assert ex.synonyms == []
        assert ex.context == expected["context"]
        assert "confidence" not in ex.model_dump()
        assert ex.reasoning == ("Production enhancement returned exact grounded terms.")


@pytest.mark.asyncio
async def test_generator_passes_exact_source_text_to_labeler():
    captured_source_texts = []

    async def enhance_query(query: str, tenant_id: str, source_text: str):
        assert tenant_id == "acme:synthetic"
        captured_source_texts.append(source_text)
        return {
            "original_query": query,
            "enhanced_query": f"{query} encoder decoder architecture",
            "expansion_terms": ["encoder", "decoder", "architecture"],
            "synonyms": [],
            "reasoning": "Production enhancement returned exact grounded terms.",
        }

    generator = QueryEnhancementGenerator(query_enhancer=enhance_query)
    sampled = [
        {
            "title": "transformer attention mechanism",
            "description": "encoder decoder architecture improves context windows",
            "content_type": "video",
        },
        {
            "title": "radium discovery",
            "description": "chemistry isolation laboratory",
            "content_type": "document",
        },
    ]
    examples = await generator.generate(
        sampled_content=sampled,
        target_count=1,
        tenant_id="acme:synthetic",
    )

    assert captured_source_texts == [
        "transformer attention mechanism\n"
        "encoder decoder architecture improves context windows"
    ]
    assert examples[0].expansion_terms == ["encoder", "decoder", "architecture"]


@pytest.mark.asyncio
async def test_generator_rejects_count_above_unique_grounded_query_capacity():
    calls = []

    async def flaky_enhancement(query: str, tenant_id: str, source_text: str):
        calls.append((query, tenant_id, source_text))
        if len(calls) == 1:
            raise ValueError("first candidate rejected")
        return {
            "original_query": query,
            "enhanced_query": f"{query} encoder",
            "expansion_terms": ["encoder"],
            "synonyms": [],
            "reasoning": "Production enhancement returned a grounded term.",
        }

    with pytest.raises(RuntimeError) as error:
        await QueryEnhancementGenerator(query_enhancer=flaky_enhancement).generate(
            sampled_content=[
                {
                    "title": "transformer attention",
                    "description": "encoder decoder architecture",
                    "content_type": "video",
                },
                {
                    "title": "radium discovery",
                    "description": "chemistry isolation laboratory",
                    "content_type": "document",
                },
            ],
            target_count=6,
            tenant_id="acme:synthetic",
        )

    assert str(error.value) == (
        "query_enhancement optimizer callback query_enhancer failed for "
        "tenant='acme:synthetic' query='encoder decoder architecture'"
    )
    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "first candidate rejected"
    assert calls == [
        (
            "encoder decoder architecture",
            "acme:synthetic",
            "transformer attention\nencoder decoder architecture",
        )
    ]


@pytest.mark.asyncio
async def test_generator_skips_topic_without_source_expansion_terms():
    calls: list[str] = []

    async def enhance_query(query: str, tenant_id: str, source_text: str):
        calls.append(query)
        return {
            "original_query": query,
            "enhanced_query": f"{query} radium discovery",
            "expansion_terms": ["radium discovery"],
            "synonyms": [],
            "reasoning": "Production enhancement returned a grounded phrase.",
        }

    generator = QueryEnhancementGenerator(query_enhancer=enhance_query)

    examples = await generator.generate(
        sampled_content=[
            {"title": "transformer attention", "content_type": "video"},
            {
                "title": "radium discovery",
                "description": "chemistry isolation laboratory",
                "content_type": "document",
            },
        ],
        target_count=1,
        tenant_id="acme:synthetic",
    )

    assert [(example.query, example.context) for example in examples] == [
        ("chemistry isolation laboratory", "document")
    ]
    assert calls == ["chemistry isolation laboratory"]


@pytest.mark.asyncio
async def test_service_response_serializes_to_simba_demo_shape(qe_service):
    """Each demo must round-trip into the ``{"query","enhanced_query",...}``
    dict run_simba_optimization unpacks into a dspy.Example, and must NOT be an
    identity pair (which run_simba skips)."""
    request = SyntheticDataRequest(
        tenant_id=qe_service.tenant_id,
        optimizer="query_enhancement",
        count=4,
        vespa_sample_size=2,
        max_profiles=1,
    )
    response = await qe_service.service.generate(request)

    for item in response.data:
        decoded = json.loads(json.dumps(item, default=str))
        assert decoded["enhanced_query"] == (
            f"{decoded['query']} {' '.join(qe_service.expansion_terms)}"
        )
        assert decoded["expansion_terms"] == qe_service.expansion_terms
