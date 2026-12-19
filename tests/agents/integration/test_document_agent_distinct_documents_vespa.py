"""DocumentAgent returns up to ``limit`` distinct documents from real Vespa.

Ingestion stores a text file as several windows and a PDF as several pages,
each its own Vespa document sharing ``document_id``. The corpus is verbatim
keyframe descriptions from ``data/testset``: text files ingested through the
production segmentation and embedding path (LateOn windows from the cluster's
PyLate service) and PDFs whose pages print one description each, rendered and
embedded by Tomoro ColQwen3 on the cluster's vLLM. The agent is built as the
runtime builds it, its query encoders resolved from the shipped profiles
through the configured inference services. The top ``limit`` windows (and
pages) sit in fewer than ``limit`` documents, so a search that asked Vespa
for ``limit`` hits and then keyed by ``document_id`` returns fewer documents
than asked. Each strategy must instead return the best ``limit`` documents,
each carried by its best window or page.
"""

from __future__ import annotations

import asyncio
import json
import textwrap
import threading
import uuid
from pathlib import Path

import numpy as np
import pytest
import requests
import yaml

import cogniverse_agents.search.vespa_query as vespa_query_module
from cogniverse_agents.document_agent import (
    DOCUMENT_ID_FIELD,
    DocumentAgent,
    DocumentAgentDeps,
)
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    SystemConfig,
    profile_embedding_service,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime.ingestion.processing_strategy_set import ProcessingStrategySet
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from cogniverse_runtime.ingestion.strategies import (
    DocumentSegmentationStrategy,
    DocumentTextEmbeddingStrategy,
    DocumentVisualEmbeddingStrategy,
    DocumentVisualSegmentationStrategy,
    NoDescriptionStrategy,
    NoTranscriptionStrategy,
)
from cogniverse_vespa.ingestion_client import VespaPyClient
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    load_raw_schema_json,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_docker,
    pytest.mark.requires_models,
]

TENANT = "docdistinct_rt"
CONTENT_ID = "corpus7"
QUERY = "a person shoveling snow"
SCHEMAS_DIR = Path("configs/schemas")
DESCRIPTIONS_DIR = Path("data/testset/evaluation/processed/descriptions")
PROFILES = json.loads(Path("configs/config.json").read_text())["backend"]["profiles"]
# The ColPali page profile and the text profile beside it, as the CUDA
# overlay selects them.
_CUDA_CONFIG = yaml.safe_load(Path("charts/cogniverse/values.cuda.yaml").read_text())[
    "config"
]
VISUAL_PROFILE = _CUDA_CONFIG["defaultProfiles"]["document"]
(TEXT_PROFILE,) = _CUDA_CONFIG["defaultProfilesBeside"]["document"]

# document_id -> (video, keyframes): a text file of those keyframes'
# descriptions, one paragraph each.
TEXT_DOCUMENTS = {
    "stonewall": ("v_-pkfcMUIEMo", ("0", "1", "2", "3", "4", "5")),
    "driveway": ("v_-IMXSEIabMM", ("4", "5", "6", "7")),
    "campfire": ("v_-D1gdv_gQyw", ("1", "2", "3", "4")),
    "gym": ("v_-HpCLXdtcas", ("0", "1", "2")),
    "kitchen": ("v_-nl4G-00PtA", ("0", "1")),
}
# document_id -> (video, keyframes): a PDF printing one description per page.
VISUAL_DOCUMENTS = {
    "stonewall": ("v_-pkfcMUIEMo", ("0", "1", "3")),
    "yard": ("v_-pkfcMUIEMo", ("2", "6")),
    "driveway": ("v_-IMXSEIabMM", ("5", "7")),
    "campfire": ("v_-D1gdv_gQyw", ("1",)),
    "gym": ("v_-HpCLXdtcas", ("0",)),
}

# The ungrouped query's ranking of this corpus for QUERY, per document: its
# order by best window (page) and which window (page) that is.
TEXT_ORDER = ["stonewall", "driveway", "campfire", "kitchen", "gym"]
BEST_WINDOW = {"stonewall": 0, "driveway": 0, "campfire": 1, "kitchen": 0, "gym": 0}
VISUAL_ORDER = ["driveway", "yard", "stonewall", "campfire", "gym"]
BEST_PAGE = {"driveway": 1, "yard": 1, "stonewall": 3, "campfire": 1, "gym": 1}


def _descriptions(video: str, keyframes: tuple[str, ...]) -> list[str]:
    described = json.loads((DESCRIPTIONS_DIR / f"{video}.json").read_text())
    return [described[keyframe] for keyframe in keyframes]


def _write_text_documents(directory: Path) -> None:
    for document_id, (video, keyframes) in TEXT_DOCUMENTS.items():
        (directory / f"{document_id}.txt").write_text(
            "\n\n".join(_descriptions(video, keyframes))
        )


def _write_pdfs(directory: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=30)
    for document_id, (video, keyframes) in VISUAL_DOCUMENTS.items():
        pages = []
        for description in _descriptions(video, keyframes):
            page = Image.new("RGB", (1240, 1754), "white")
            draw = ImageDraw.Draw(page)
            y = 90
            for paragraph in description.split("\n"):
                for line in textwrap.wrap(paragraph, width=70) or [""]:
                    draw.text((90, y), line, fill="black", font=font)
                    y += 40
            pages.append(page)
        pages[0].save(
            directory / f"{document_id}.pdf",
            format="PDF",
            resolution=150,
            save_all=True,
            append_images=pages[1:],
        )


class _Context:
    def __init__(self, output_dir: Path):
        self.profile_output_dir = output_dir
        self.logger = type(
            "Log",
            (),
            {
                "info": staticmethod(lambda message: None),
                "warning": staticmethod(lambda message: None),
                "error": staticmethod(lambda message: None),
            },
        )()


class _BackendAdapter:
    """The ``ingest_documents`` interface the generator feeds through."""

    def __init__(self, client: VespaPyClient):
        self._client = client

    def ingest_documents(self, documents, schema_name):
        prepared = [self._client.process(doc) for doc in documents]
        success, failed = self._client._feed_prepared_batch(prepared)
        return {
            "success_count": success,
            "failed_count": len(failed),
            "failed_documents": failed,
            "total_documents": len(documents),
        }


def _ingest(
    http_port: int,
    schema: str,
    base_schema: str,
    profile: str,
    service_url: str,
    segmentation,
    embedding,
    source: Path,
    output_dir: Path,
    segments_key: str,
):
    """Segment ``source`` and embed and feed it as the profile's pipeline does."""
    strategies = ProcessingStrategySet(
        segmentation=segmentation,
        transcription=NoTranscriptionStrategy(),
        description=NoDescriptionStrategy(),
        embedding=embedding,
    )
    segmented = asyncio.run(
        strategies._process_segmentation(
            segmentation, source, None, _Context(output_dir)
        )
    )
    client = VespaPyClient(
        config={
            "schema_name": schema,
            "base_schema_name": base_schema,
            "url": "http://localhost",
            "port": http_port,
            "schema_loader": FilesystemSchemaLoader(SCHEMAS_DIR),
        }
    )
    client.connect()
    settings = PROFILES[profile]
    generator = EmbeddingGeneratorImpl(
        config={
            "embedding_model": settings["embedding_model"],
            "embedding_type": settings["embedding_type"],
            "model_loader": settings["model_loader"],
            "schema_name": schema,
            "remote_inference_url": service_url,
        },
        backend_client=_BackendAdapter(client),
    )
    result = generator.generate_embeddings(
        {"video_id": CONTENT_ID, segments_key: segmented[segments_key]},
        output_dir=output_dir,
    )
    assert result.errors == []
    return result


def _visible_ids(http_port: int, schema: str) -> list[str]:
    response = requests.post(
        f"http://localhost:{http_port}/search/",
        json={
            "yql": f"select * from {schema} where true",
            "model.restrict": schema,
            "hits": 400,
        },
        timeout=15,
    )
    assert response.status_code == 200, response.text[:300]
    return sorted(
        hit["id"].rsplit("::", 1)[1]
        for hit in response.json()["root"].get("children", [])
    )


@pytest.fixture(scope="module")
def service_urls(remote_inference) -> dict[str, str]:
    """The cluster endpoints of the services the two profiles embed with."""
    return {
        service: remote_inference.resolve(service).base_url
        for service in (
            profile_embedding_service(PROFILES[TEXT_PROFILE]),
            profile_embedding_service(PROFILES[VISUAL_PROFILE]),
        )
    }


@pytest.fixture(scope="module")
def encoder_config(service_urls):
    """The merged config the runtime hands the agent: shipped profiles and
    the system's inference service URLs."""
    store = InMemoryConfigStore()
    store.initialize()
    manager = ConfigManager(store=store)
    manager.set_system_config(SystemConfig(inference_service_urls=service_urls))
    return get_config(SYSTEM_TENANT_ID, manager)


@pytest.fixture(scope="module")
def corpus(shared_vespa, service_urls, tmp_path_factory):
    from cogniverse_vespa.ranking_strategy_extractor import (
        extract_all_ranking_strategies,
        save_ranking_strategies,
    )

    save_ranking_strategies(
        extract_all_ranking_strategies(SCHEMAS_DIR),
        SCHEMAS_DIR / "ranking_strategies.json",
    )
    text_schema = deploy_tenant_schema(
        shared_vespa, tenant_id=TENANT, base_schema_name="document_text"
    )
    visual_schema = deploy_tenant_schema(
        shared_vespa, tenant_id=TENANT, base_schema_name="document_visual"
    )
    http_port = shared_vespa["http_port"]
    text_dir = tmp_path_factory.mktemp("document_text")
    pdf_dir = tmp_path_factory.mktemp("document_pdfs")
    _write_text_documents(text_dir)
    _write_pdfs(pdf_dir)

    text = _ingest(
        http_port,
        text_schema,
        "document_text",
        TEXT_PROFILE,
        service_urls[profile_embedding_service(PROFILES[TEXT_PROFILE])],
        DocumentSegmentationStrategy(),
        DocumentTextEmbeddingStrategy(),
        text_dir,
        tmp_path_factory.mktemp("document_text_out"),
        "document_files",
    )
    visual = _ingest(
        http_port,
        visual_schema,
        "document_visual",
        VISUAL_PROFILE,
        service_urls[profile_embedding_service(PROFILES[VISUAL_PROFILE])],
        DocumentVisualSegmentationStrategy(),
        DocumentVisualEmbeddingStrategy(),
        pdf_dir,
        tmp_path_factory.mktemp("document_visual_out"),
        "document_pages",
    )
    expected_pages = sorted(
        f"{CONTENT_ID}_{document_id}_p{page}"
        for document_id, (_, keyframes) in VISUAL_DOCUMENTS.items()
        for page in range(1, len(keyframes) + 1)
    )
    for _ in range(60):
        text_ids = _visible_ids(http_port, text_schema)
        if (
            len(text_ids) == text.documents_fed
            and _visible_ids(http_port, visual_schema) == expected_pages
        ):
            break
        threading.Event().wait(0.5)
    assert len(_visible_ids(http_port, text_schema)) == text.documents_fed
    assert _visible_ids(http_port, visual_schema) == expected_pages
    assert visual.documents_fed == len(expected_pages)

    yield {
        "http_port": http_port,
        "text_schema": text_schema,
        "visual_schema": visual_schema,
        "text_dir": text_dir,
        "pdf_dir": pdf_dir,
        "text_ids": _visible_ids(http_port, text_schema),
    }

    from vespa.application import Vespa

    app = Vespa(url="http://localhost", port=http_port)
    for schema in (text_schema, visual_schema):
        for doc_id in _visible_ids(http_port, schema):
            app.delete_data(schema=schema, data_id=doc_id, namespace=TENANT)


def _agent(http_port: int, encoder_config, tenant: str = TENANT) -> DocumentAgent:
    return DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile="document_text_semantic",
            visual_profile="document_visual_colpali",
            tenant_id=tenant,
            vespa_endpoint=f"http://localhost:{http_port}",
            encoder_config=encoder_config,
            deployed_document_schemas=("document_text", "document_visual"),
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
        )
    )


@pytest.fixture
def agent(corpus, encoder_config) -> DocumentAgent:
    return _agent(corpus["http_port"], encoder_config)


def _query_tensor(embedding: np.ndarray) -> dict[str, list]:
    return {str(i): row.tolist() for i, row in enumerate(embedding)}


def _ungrouped_hits(corpus, agent, strategy: str) -> list[dict]:
    """Every window (or page) from a plain, ungrouped query with the agent's
    own query encoder, best first."""
    schema = corpus[f"{strategy}_schema"]
    params = {"model.restrict": schema, "hits": 400}
    if strategy == "text":
        embedding = np.asarray(agent.text_query_encoder.encode(QUERY))
        params.update(
            yql=f"select * from {schema} where userQuery()",
            query=QUERY,
            **{
                "ranking.profile": "hybrid_float_bm25",
                "input.query(qt)": _query_tensor(embedding),
            },
        )
    else:
        embedding = np.asarray(agent.query_encoder.encode(QUERY))
        binary = np.packbits(
            np.where(embedding > 0, 1, 0).astype(np.uint8), axis=-1
        ).astype(np.int8)
        params.update(
            yql=f"select * from {schema} where true",
            **{
                "ranking.profile": "phased",
                "input.query(qt)": _query_tensor(embedding),
                "input.query(qtb)": _query_tensor(binary),
            },
        )
    response = requests.post(
        f"http://localhost:{corpus['http_port']}/search/", json=params, timeout=30
    )
    assert response.status_code == 200, response.text[:300]
    return response.json()["root"]["children"]


def _ungrouped(corpus, agent, strategy: str) -> dict[str, dict]:
    """Every window (or page) by id, from the ungrouped query."""
    return {
        hit["id"].rsplit("::", 1)[1]: hit
        for hit in _ungrouped_hits(corpus, agent, strategy)
    }


def _window_id(document_id: str, window_index: int) -> str:
    return f"{CONTENT_ID}_{document_id}_w{window_index:04d}"


def _page_id(document_id: str, page_number: int) -> str:
    return f"{CONTENT_ID}_{document_id}_p{page_number}"


def test_agent_groups_by_each_document_schema_identity_field():
    for base in ("document_text", "document_visual"):
        assert load_raw_schema_json(base)["document_mapping"]["id"] == (
            DOCUMENT_ID_FIELD
        )


def test_corpus_puts_top_windows_and_pages_in_fewer_documents(agent, corpus):
    top_windows = [
        hit["id"].rsplit("::", 1)[1]
        for hit in _ungrouped_hits(corpus, agent, "text")[:3]
    ]
    assert top_windows == [
        _window_id("stonewall", 0),
        _window_id("stonewall", 1),
        _window_id("driveway", 0),
    ]
    top_pages = [
        hit["id"].rsplit("::", 1)[1]
        for hit in _ungrouped_hits(corpus, agent, "visual")[:4]
    ]
    assert top_pages == [
        _page_id("driveway", 1),
        _page_id("yard", 1),
        _page_id("driveway", 2),
        _page_id("yard", 2),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 10])
async def test_text_returns_limit_distinct_documents_by_best_window(
    agent, corpus, limit
):
    windows = _ungrouped(corpus, agent, "text")
    best = [windows[_window_id(doc, BEST_WINDOW[doc])] for doc in TEXT_ORDER[:limit]]
    sources = {
        doc: (corpus["text_dir"] / f"{doc}.txt").read_text() for doc in TEXT_ORDER
    }
    results = await agent.search_documents(QUERY, strategy="text", limit=limit)

    assert [r.document_id for r in results] == TEXT_ORDER[:limit]
    assert [r.relevance_score for r in results] == [hit["relevance"] for hit in best]
    assert [r.content_preview for r in results] == [
        sources[doc][hit["fields"]["chunk_start"] : hit["fields"]["chunk_end"]][:200]
        for doc, hit in zip(TEXT_ORDER, best)
    ]
    # The whole matched window rides the hit, past where the preview stops.
    passages = [
        sources[doc][hit["fields"]["chunk_start"] : hit["fields"]["chunk_end"]]
        for doc, hit in zip(TEXT_ORDER, best)
    ]
    assert [r.metadata for r in results] == [
        {"full_text": passage} for passage in passages
    ]
    assert [len(passage) > 200 for passage in passages] == [True] * len(passages)
    assert [
        (r.document_url, r.title, r.document_type, r.strategy_used) for r in results
    ] == [
        (str(corpus["text_dir"] / f"{doc}.txt"), f"{doc}.txt", "txt", "text")
        for doc in TEXT_ORDER[:limit]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 10])
async def test_visual_returns_limit_distinct_documents_by_best_page(
    agent, corpus, limit
):
    pages = _ungrouped(corpus, agent, "visual")
    results = await agent.search_documents(QUERY, strategy="visual", limit=limit)

    assert [r.document_id for r in results] == VISUAL_ORDER[:limit]
    assert [(r.page_number, r.relevance_score) for r in results] == [
        (BEST_PAGE[doc], pages[_page_id(doc, BEST_PAGE[doc])]["relevance"])
        for doc in VISUAL_ORDER[:limit]
    ]
    assert [
        (r.document_url, r.title, r.page_count, r.strategy_used) for r in results
    ] == [
        (
            str(corpus["pdf_dir"] / f"{doc}.pdf"),
            f"{doc}.pdf",
            len(VISUAL_DOCUMENTS[doc][1]),
            "visual",
        )
        for doc in VISUAL_ORDER[:limit]
    ]


@pytest.mark.asyncio
async def test_hybrid_fuses_per_document_rankings(agent):
    results = await agent.search_documents(QUERY, strategy="hybrid", limit=3)

    # visual [driveway, yard, stonewall] and text [stonewall, driveway, campfire]:
    # each document on the better of its ranks, the text search's first on a tie
    assert [(r.document_id, r.relevance_score) for r in results] == [
        ("stonewall", 1 / 61),
        ("driveway", 1 / 61),
        ("yard", 1 / 62),
    ]
    assert [(r.strategy_used, r.page_number) for r in results] == [
        ("hybrid", 3),
        ("hybrid", 1),
        ("hybrid", 1),
    ]


@pytest.mark.asyncio
async def test_text_query_matching_no_window_returns_no_documents(agent):
    assert await agent.search_documents("zulu", strategy="text", limit=3) == []


@pytest.mark.asyncio
async def test_hybrid_with_limit_two_keeps_two_documents(agent):
    results = await agent.search_documents(QUERY, strategy="hybrid", limit=2)

    # visual [driveway, yard] and text [stonewall, driveway]
    assert [(r.document_id, r.relevance_score) for r in results] == [
        ("stonewall", 1 / 61),
        ("driveway", 1 / 61),
    ]


@pytest.mark.asyncio
async def test_concurrent_searches_each_get_their_own_documents(
    corpus, encoder_config, monkeypatch
):
    """Twelve searches in flight on one agent at once each get exactly the
    documents their own strategy and limit select."""
    requests_in_flight = 14  # 10 single-strategy + 2 hybrid (two posts each)
    barrier = threading.Barrier(requests_in_flight, timeout=120)
    real_post = vespa_query_module.vespa_search_post

    def _post_after_all_arrive(endpoint, params, *, timeout_s, correlation_id):
        barrier.wait()
        return real_post(
            endpoint, params, timeout_s=timeout_s, correlation_id=correlation_id
        )

    monkeypatch.setattr(vespa_query_module, "vespa_search_post", _post_after_all_arrive)
    agent = _agent(corpus["http_port"], encoder_config)
    calls = [("text", limit) for limit in (1, 2, 3, 4, 5)]
    calls += [("visual", limit) for limit in (1, 2, 3, 4, 2)]
    calls += [("hybrid", 3), ("hybrid", 2)]

    results = await asyncio.gather(
        *(
            agent.search_documents(QUERY, strategy=strategy, limit=limit)
            for strategy, limit in calls
        )
    )

    expected = {
        "text": TEXT_ORDER,
        "visual": VISUAL_ORDER,
    }
    assert [[r.document_id for r in batch] for batch in results] == [
        expected[strategy][:limit]
        if strategy != "hybrid"
        else {
            3: ["stonewall", "driveway", "yard"],
            2: ["stonewall", "driveway"],
        }[limit]
        for strategy, limit in calls
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["text", "visual", "hybrid"])
async def test_vespa_down_raises_with_the_endpoint(strategy, encoder_config):
    dead_port = 29071
    agent = _agent(dead_port, encoder_config)

    with pytest.raises(requests.ConnectionError) as excinfo:
        await agent.search_documents(QUERY, strategy=strategy, limit=3)

    assert f"port={dead_port}" in str(excinfo.value)


@pytest.mark.asyncio
async def test_undeployed_tenant_schema_raises_the_vespa_error(corpus, encoder_config):
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile="document_text_semantic",
            visual_profile="document_visual_colpali",
            tenant_id=f"docdistinct_missing{uuid.uuid4().hex[:6]}",
            vespa_endpoint=f"http://localhost:{corpus['http_port']}",
            encoder_config=encoder_config,
            deployed_document_schemas=("document_text",),
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
        )
    )

    with pytest.raises(vespa_query_module.VespaSearchError) as excinfo:
        await agent.search_documents(QUERY, strategy="text", limit=3)

    assert str(excinfo.value).startswith("Vespa search returned 400: ")
