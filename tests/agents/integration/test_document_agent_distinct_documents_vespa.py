"""DocumentAgent returns up to ``limit`` distinct documents from real Vespa.

Ingestion stores a text file as several windows and a PDF as several pages,
each its own Vespa document sharing ``document_id``. The corpus is verbatim
keyframe descriptions from ``data/testset``: text files ingested through the
production segmentation and embedding path and PDFs whose pages print one
description each, rendered and embedded by the page profile's model. The
agent is built as the runtime builds it, on the shipped default document
profiles, its query encoders and search backend resolved through the
configured inference services. The top ``limit`` windows (and
pages) sit in fewer than ``limit`` documents, so a search that asked Vespa
for ``limit`` hits and then keyed by ``document_id`` returns fewer documents
than asked. Each strategy must instead return the best ``limit`` documents,
each carried by its best window or page.

A second corpus holds PDFs with a text layer, ingested by both pipelines as an
upload is: a document found by its page alone carries the text of that page,
read from the text index.
"""

from __future__ import annotations

import asyncio
import json
import re
import textwrap
import threading
import uuid
from pathlib import Path

import httpr
import numpy as np
import pytest
import requests

from cogniverse_agents.cited_answer_agent import ANSWER_ITEM_TEXT_CHARS
from cogniverse_agents.document_agent import (
    DOCUMENT_ID_FIELD,
    PAGE_TEXT_READ_ROWS,
    DocumentAgent,
    DocumentAgentDeps,
    DocumentSearchInput,
)
from cogniverse_agents.search.vespa_query import (
    VespaSearchError,
    maxsim_profile_ranking,
    maxsim_query_inputs,
)
from cogniverse_agents.search_plan_agent import FoundItem, found_lines
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.unified_config import profile_embedding_service
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime.agent_dispatcher import found_items
from cogniverse_runtime.ingestion.document_text import extract_document_text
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
from cogniverse_sdk.interfaces.backend import SchemaNotDeployedError
from cogniverse_vespa.config_utils import calculate_config_port
from cogniverse_vespa.ingestion_client import VespaPyClient
from tests.utils.pdf_fixture import write_text_pdf
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    load_raw_schema_json,
    make_config_manager,
    schema_full_name,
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
_BACKEND = json.loads(Path("configs/config.json").read_text())["backend"]
PROFILES = _BACKEND["profiles"]
# The shipped default document profiles: the page profile and the text
# profile beside it.
VISUAL_PROFILE = _BACKEND["default_profiles"]["document"]["profile"]
(TEXT_PROFILE,) = _BACKEND["default_profiles"]["document"]["beside"]
TEXT_SCHEMA = PROFILES[TEXT_PROFILE]["schema_name"]
VISUAL_SCHEMA = PROFILES[VISUAL_PROFILE]["schema_name"]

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

# This corpus for QUERY: the documents' order by best page, and which page that
# is.
VISUAL_ORDER = ["driveway", "yard", "stonewall", "gym", "campfire"]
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
            **{
                key: settings[key]
                for key in ("modalities", "model_config")
                if key in settings
            },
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
def config_manager(shared_vespa, service_urls):
    """The runtime's config on the session's Vespa: shipped profiles and the
    system's inference service URLs."""
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()
    yield make_config_manager(shared_vespa, inference_service_urls=service_urls)
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture(scope="module")
def encoder_config(config_manager):
    """The merged config the runtime hands the agent."""
    return get_config(SYSTEM_TENANT_ID, config_manager)


@pytest.fixture(scope="module")
def corpus(shared_vespa, service_urls, config_manager, tmp_path_factory):
    from cogniverse_vespa.ranking_strategy_extractor import (
        extract_all_ranking_strategies,
        save_ranking_strategies,
    )

    save_ranking_strategies(
        extract_all_ranking_strategies(SCHEMAS_DIR),
        SCHEMAS_DIR / "ranking_strategies.json",
    )
    text_schema = deploy_tenant_schema(
        shared_vespa,
        tenant_id=TENANT,
        base_schema_name=TEXT_SCHEMA,
        config_manager=config_manager,
    )
    visual_schema = deploy_tenant_schema(
        shared_vespa,
        tenant_id=TENANT,
        base_schema_name=VISUAL_SCHEMA,
        config_manager=config_manager,
    )
    http_port = shared_vespa["http_port"]
    text_dir = tmp_path_factory.mktemp("document_text")
    pdf_dir = tmp_path_factory.mktemp("document_pdfs")
    _write_text_documents(text_dir)
    _write_pdfs(pdf_dir)

    text = _ingest(
        http_port,
        text_schema,
        TEXT_SCHEMA,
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
        VISUAL_SCHEMA,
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


def _agent(
    http_port: int,
    config_manager,
    tenant: str = TENANT,
    deployed: tuple[str, ...] = (VISUAL_SCHEMA, TEXT_SCHEMA),
) -> DocumentAgent:
    """The document agent as the dispatcher builds it for a tenant on the
    shipped default document profiles, reading Vespa at ``http_port``."""
    config = get_config(SYSTEM_TENANT_ID, config_manager)
    return DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile=TEXT_PROFILE,
            visual_profile=VISUAL_PROFILE,
            tenant_id=tenant,
            vespa_endpoint=f"http://localhost:{http_port}",
            encoder_config=config,
            deployed_document_schemas=deployed,
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
            config_manager=config_manager,
            backend_type="vespa",
            backend_config={
                "url": "http://localhost",
                "port": http_port,
                "config_port": calculate_config_port(http_port),
                "backend": config.get("backend", {}),
            },
        )
    )


@pytest.fixture
def agent(corpus, config_manager) -> DocumentAgent:
    return _agent(corpus["http_port"], config_manager)


def _ungrouped_hits(corpus, agent, strategy: str, query: str = QUERY) -> list[dict]:
    """Every window (or page) from a plain, ungrouped query with the agent's
    own query encoder, best first."""
    schema = corpus[f"{strategy}_schema"]
    params = {"model.restrict": schema, "hits": 400}
    if strategy == "text":
        embedding = np.asarray(agent.text_query_encoder.encode(query))
        params.update(
            yql=(
                f"select * from {schema} where "
                "({targetHits: 400}nearestNeighbor(embedding, qt)) or userQuery()"
            ),
            query=query,
            **{
                "ranking.profile": PROFILES[TEXT_PROFILE]["default_ranking"],
                "input.query(qt)": embedding.tolist(),
            },
        )
    else:
        embedding = np.asarray(agent.query_encoder.encode(QUERY), dtype=np.float32)
        ranking = maxsim_profile_ranking(VISUAL_PROFILE, {"backend": _BACKEND})
        params.update(
            yql=f"select * from {schema} where true",
            **{"ranking.profile": ranking, **maxsim_query_inputs(ranking, embedding)},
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


def _best_windows(corpus, agent, query: str = QUERY) -> list[tuple[str, dict]]:
    """Each text document with its best window, in the order of those windows,
    read off the ungrouped query."""
    best: dict[str, dict] = {}
    for hit in _ungrouped_hits(corpus, agent, "text", query):
        best.setdefault(hit["fields"][DOCUMENT_ID_FIELD], hit)
    return list(best.items())


def _fused(text_order: list[str], limit: int) -> list[tuple[str, float]]:
    """The hybrid search's documents and scores for ``limit``: each document on
    the better of its two ranks, the text search's first on a tie."""
    ranks: dict[str, tuple[int, int]] = {}
    for source, order in enumerate((text_order[:limit], VISUAL_ORDER[:limit])):
        for rank, document_id in enumerate(order, 1):
            ranks[document_id] = min(
                ranks.get(document_id, (rank, source)), (rank, source)
            )
    ordered = sorted(ranks, key=ranks.__getitem__)[:limit]
    return [(document_id, 1 / (60 + ranks[document_id][0])) for document_id in ordered]


def _page_id(document_id: str, page_number: int) -> str:
    return f"{CONTENT_ID}_{document_id}_p{page_number}"


def test_agent_groups_by_each_document_schema_identity_field():
    assert (TEXT_SCHEMA, VISUAL_SCHEMA) == (
        "document_text_embeddinggemma2_sv",
        "document_pplx_page_mv",
    )
    for base in (TEXT_SCHEMA, VISUAL_SCHEMA):
        assert load_raw_schema_json(base)["document_mapping"]["id"] == (
            DOCUMENT_ID_FIELD
        )


def test_corpus_puts_top_windows_and_pages_in_fewer_documents(agent, corpus):
    windows = _ungrouped_hits(corpus, agent, "text")
    assert len(windows) == len(corpus["text_ids"])
    documents = [hit["fields"][DOCUMENT_ID_FIELD] for hit in windows]
    assert set(documents) == set(TEXT_DOCUMENTS)
    # Asked for five windows, a search sees fewer than five documents.
    assert len(set(documents[: len(TEXT_DOCUMENTS)])) < len(TEXT_DOCUMENTS)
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
    ranked = _best_windows(corpus, agent)
    order = [doc for doc, _ in ranked]
    best = [hit for _, hit in ranked[:limit]]
    sources = {doc: (corpus["text_dir"] / f"{doc}.txt").read_text() for doc in order}
    results = await agent.search_documents(QUERY, strategy="text", limit=limit)

    assert sorted(order) == sorted(TEXT_DOCUMENTS)
    assert [r.document_id for r in results] == order[:limit]
    assert [r.relevance_score for r in results] == [hit["relevance"] for hit in best]
    assert [r.content_preview for r in results] == [
        sources[doc][hit["fields"]["chunk_start"] : hit["fields"]["chunk_end"]][:200]
        for doc, hit in zip(order, best)
    ]
    # The whole matched window rides the hit, past where the preview stops.
    passages = [
        sources[doc][hit["fields"]["chunk_start"] : hit["fields"]["chunk_end"]]
        for doc, hit in zip(order, best)
    ]
    assert [r.metadata for r in results] == [
        {"full_text": passage, "section_headings": ""} for passage in passages
    ]
    assert [len(passage) > 200 for passage in passages] == [True] * len(passages)
    assert [
        (r.document_url, r.title, r.document_type, r.strategy_used) for r in results
    ] == [
        (str(corpus["text_dir"] / f"{doc}.txt"), f"{doc}.txt", "txt", "text")
        for doc in order[:limit]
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
@pytest.mark.parametrize("limit", [2, 3])
async def test_hybrid_fuses_per_document_rankings(agent, corpus, limit):
    text_order = [doc for doc, _ in _best_windows(corpus, agent)]
    results = await agent.search_documents(QUERY, strategy="hybrid", limit=limit)

    assert [(r.document_id, r.relevance_score) for r in results] == _fused(
        text_order, limit
    )
    paged = set(VISUAL_ORDER[:limit])
    assert [(r.strategy_used, r.page_number) for r in results] == [
        ("hybrid", BEST_PAGE[r.document_id] if r.document_id in paged else 1)
        for r in results
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed", "query", "strategy"),
    [
        (VISUAL_PROFILE, QUERY, "hybrid"),
        (TEXT_PROFILE, QUERY, "hybrid"),
        (VISUAL_PROFILE, "a picture of a person shoveling snow", "auto"),
    ],
)
async def test_a_search_answers_from_the_profile_whose_embedder_is_up(
    failed, query, strategy, agent, corpus, shared_vespa, service_urls
):
    """The query embedder of one document profile refuses connections: the
    search returns exactly the other profile's documents and names the one that
    did not run. So does an automatic search that picked the failed profile."""
    windows = _best_windows(corpus, agent, query)
    text_order = [doc for doc, _ in windows]
    expected = {VISUAL_PROFILE: text_order, TEXT_PROFILE: VISUAL_ORDER}[failed][:3]
    scores = {
        "hybrid": [1 / 61, 1 / 62, 1 / 63],
        "auto": [hit["relevance"] for _, hit in windows[:3]],
    }[strategy]
    dead = {profile_embedding_service(PROFILES[failed]): "http://localhost:29071"}
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()
    try:
        half_up = _agent(
            corpus["http_port"],
            make_config_manager(
                shared_vespa, inference_service_urls={**service_urls, **dead}
            ),
        )
        output = await half_up._process_impl(
            DocumentSearchInput(query=query, strategy=strategy, limit=3)
        )
    finally:
        # The service URLs are stored in the module's Vespa: put them back for
        # the tests that read them after this one.
        make_config_manager(shared_vespa, inference_service_urls=service_urls)
        BackendRegistry._backend_instances.clear()
        QueryEncoderFactory._encoder_cache.clear()

    assert [r.document_id for r in output.results] == expected
    assert [r.relevance_score for r in output.results] == pytest.approx(
        scores, abs=1e-6
    )
    assert output.degraded_profiles == [{"profile": failed, "reason": "encode_failed"}]


@pytest.mark.asyncio
async def test_a_word_no_window_holds_returns_the_nearest_documents(agent, corpus):
    query = "zulu"
    assert [
        doc
        for doc in TEXT_DOCUMENTS
        if query in (corpus["text_dir"] / f"{doc}.txt").read_text().lower()
    ] == []

    results = await agent.search_documents(query, strategy="text", limit=3)

    assert [r.document_id for r in results] == [
        doc for doc, _ in _best_windows(corpus, agent, query)
    ][:3]


@pytest.mark.asyncio
async def test_concurrent_searches_each_get_their_own_documents(
    corpus, config_manager, monkeypatch
):
    """Twelve searches in flight on one agent at once each get exactly the
    documents their own strategy and limit select."""
    agent = _agent(corpus["http_port"], config_manager)
    text_order = [doc for doc, _ in _best_windows(corpus, agent)]
    # 10 single-strategy + 2 hybrid (a text and a page search each)
    requests_in_flight = 14
    barrier = asyncio.Barrier(requests_in_flight)

    def _after_all_arrive(search):
        async def _search(*args):
            await asyncio.wait_for(barrier.wait(), timeout=120)
            return await search(*args)

        return _search

    for name in ("_search_text", "_search_visual"):
        monkeypatch.setattr(agent, name, _after_all_arrive(getattr(agent, name)))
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
        "text": text_order,
        "visual": VISUAL_ORDER,
    }
    assert [[r.document_id for r in batch] for batch in results] == [
        expected[strategy][:limit]
        if strategy != "hybrid"
        else [document_id for document_id, _ in _fused(text_order, limit)]
        for strategy, limit in calls
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategy", "refused"),
    [
        ("text", httpr.ConnectError),
        # Whichever of the two searches is refused first.
        ("hybrid", (httpr.ConnectError, requests.ConnectionError)),
    ],
)
async def test_vespa_down_raises_with_the_endpoint(
    strategy, refused, corpus, config_manager
):
    # The corpus registers the tenant's schemas; the search then finds no Vespa.
    agent = _agent(29071, config_manager)

    with pytest.raises(refused) as excinfo:
        await agent.search_documents(QUERY, strategy=strategy, limit=3)

    assert re.search(r"localhost(:|\', port=)29071", str(excinfo.value))


@pytest.mark.asyncio
async def test_vespa_down_fails_a_page_search_with_the_endpoint(corpus, config_manager):
    dead_port = 29071
    agent = _agent(dead_port, config_manager)

    with pytest.raises(requests.ConnectionError) as excinfo:
        await agent.search_documents(QUERY, strategy="visual", limit=3)

    assert str(excinfo.value) == (
        f"HTTPConnectionPool(host='localhost', port={dead_port}): Max retries "
        'exceeded with url: /search/ (Caused by NewConnectionError("HTTPConnection'
        f"(host='localhost', port={dead_port}): Failed to establish a new "
        'connection: [Errno 111] Connection refused"))'
    )


@pytest.mark.asyncio
async def test_an_undeployed_tenant_schema_is_named(corpus, config_manager):
    tenant = f"docdistinct_missing{uuid.uuid4().hex[:6]}"
    agent = _agent(
        corpus["http_port"], config_manager, tenant=tenant, deployed=(TEXT_SCHEMA,)
    )

    with pytest.raises(SchemaNotDeployedError) as excinfo:
        await agent.search_documents(QUERY, strategy="text", limit=3)

    assert (
        f"has no deployed schema '{schema_full_name(TEXT_SCHEMA, tenant)}' (base "
        f"schema '{TEXT_SCHEMA}', profile '{TEXT_PROFILE}'); deploy it before "
        "searching this profile"
    ) in str(excinfo.value)


# ---------------------------------------------------------------------------
# PDFs with a text layer, in the page index and the text index
# ---------------------------------------------------------------------------

PAGED_TENANT = "docpagetext_rt"
# document_id -> the lines each page prints.
PAGED_DOCUMENTS = {
    "survey": [
        ["Tidal Survey"]
        + [
            f"Station {n} logged a spring tide of {300 + 7 * n} centimetres at the wall."
            for n in range(40)
        ],
        ["Methods"]
        + [
            f"Transect {n} was walked northward for {40 + n} minutes at low water."
            for n in range(40)
        ],
        ["Appendix"]
        + [
            f"Table {n} lists the sediment cores taken beside marker post {n}."
            for n in range(40)
        ],
    ],
    # Differs from ``survey`` in case only.
    "SURVEY": [["Bird Census", "Wardens ringed forty terns on the shingle spit."]],
    # Every page is shorter than a text window, so one window holds them all.
    "deck": [
        ["Harbour District Review"],
        ["Ferry ridership rose nine percent this spring."],
        ["The fish market moves to the north quay in June."],
        ["Dredging of the outer channel starts in autumn."],
    ],
    # Its second page holds more windows than one read of the text index.
    "ledger": [
        ["Ledger"],
        [
            f"Entry {n} records a payment of {13 * n} crowns to the salt works."
            for n in range(220)
        ],
    ],
}
# In the page index only, as a PDF without a text layer is.
PAGE_ONLY_DOCUMENT = "notice"
PAGE_ONLY_PAGES = [
    ["Harbour Notice", "The lighthouse stairs are closed for repainting."]
]
# As extracted: a page's lines, then a blank line before the next page.
DECK_TEXT = (
    "Harbour District Review\n\n"
    "Ferry ridership rose nine percent this spring.\n\n"
    "The fish market moves to the north quay in June.\n\n"
    "Dredging of the outer channel starts in autumn."
)
# query -> the document it is asked for and the page of it the page search finds.
PAGE_QUERIES = {
    "transects walked northward at low water": ("survey", 2),
    "the fish market moves to the north quay": ("deck", 3),
    "payments of crowns to the salt works": ("ledger", 2),
    "wardens ringed terns on the shingle spit": ("SURVEY", 1),
}


def _stored_windows(http_port: int, schema: str) -> list[dict]:
    """Every text window the schema holds, by document then reading order."""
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
        (hit["fields"] for hit in response.json()["root"].get("children", [])),
        key=lambda fields: (fields[DOCUMENT_ID_FIELD], fields["chunk_index"]),
    )


@pytest.fixture(scope="module")
def paged_corpus(shared_vespa, service_urls, config_manager, tmp_path_factory):
    text_schema = deploy_tenant_schema(
        shared_vespa,
        tenant_id=PAGED_TENANT,
        base_schema_name=TEXT_SCHEMA,
        config_manager=config_manager,
    )
    visual_schema = deploy_tenant_schema(
        shared_vespa,
        tenant_id=PAGED_TENANT,
        base_schema_name=VISUAL_SCHEMA,
        config_manager=config_manager,
    )
    http_port = shared_vespa["http_port"]
    text_dir = tmp_path_factory.mktemp("paged_text")
    pdf_dir = tmp_path_factory.mktemp("paged_pdfs")
    for document_id, pages in PAGED_DOCUMENTS.items():
        for directory in (text_dir, pdf_dir):
            write_text_pdf(directory / f"{document_id}.pdf", pages)
    write_text_pdf(pdf_dir / f"{PAGE_ONLY_DOCUMENT}.pdf", PAGE_ONLY_PAGES)

    text = _ingest(
        http_port,
        text_schema,
        TEXT_SCHEMA,
        TEXT_PROFILE,
        service_urls[profile_embedding_service(PROFILES[TEXT_PROFILE])],
        DocumentSegmentationStrategy(),
        DocumentTextEmbeddingStrategy(),
        text_dir,
        tmp_path_factory.mktemp("paged_text_out"),
        "document_files",
    )
    _ingest(
        http_port,
        visual_schema,
        VISUAL_SCHEMA,
        VISUAL_PROFILE,
        service_urls[profile_embedding_service(PROFILES[VISUAL_PROFILE])],
        DocumentVisualSegmentationStrategy(),
        DocumentVisualEmbeddingStrategy(),
        pdf_dir,
        tmp_path_factory.mktemp("paged_visual_out"),
        "document_pages",
    )
    expected_pages = sorted(
        f"{CONTENT_ID}_{document_id}_p{page}"
        for document_id, pages in {
            **PAGED_DOCUMENTS,
            PAGE_ONLY_DOCUMENT: PAGE_ONLY_PAGES,
        }.items()
        for page in range(1, len(pages) + 1)
    )
    for _ in range(60):
        if (
            len(_visible_ids(http_port, text_schema)) == text.documents_fed
            and _visible_ids(http_port, visual_schema) == expected_pages
        ):
            break
        threading.Event().wait(0.5)
    assert len(_visible_ids(http_port, text_schema)) == text.documents_fed
    assert _visible_ids(http_port, visual_schema) == expected_pages

    yield {
        "http_port": http_port,
        "text_schema": text_schema,
        "visual_schema": visual_schema,
        "windows": _stored_windows(http_port, text_schema),
        "texts": {
            document_id: extract_document_text(text_dir / f"{document_id}.pdf")[
                "extracted_text"
            ]
            for document_id in PAGED_DOCUMENTS
        },
    }

    from vespa.application import Vespa

    app = Vespa(url="http://localhost", port=http_port)
    for schema in (text_schema, visual_schema):
        for doc_id in _visible_ids(http_port, schema):
            app.delete_data(schema=schema, data_id=doc_id, namespace=PAGED_TENANT)


@pytest.fixture
def paged_agent(paged_corpus, config_manager) -> DocumentAgent:
    return _agent(paged_corpus["http_port"], config_manager, tenant=PAGED_TENANT)


def _windows_of(paged_corpus, document_id: str) -> list[dict]:
    return [
        window
        for window in paged_corpus["windows"]
        if window[DOCUMENT_ID_FIELD] == document_id
    ]


def _page_text(paged_corpus, document_id: str, page_number: int) -> str:
    """The text a page of the corpus carries: its document's stored windows
    that begin on the page, else the last one beginning before it."""
    windows = _windows_of(paged_corpus, document_id)
    on_page = [window for window in windows if window["page_number"] == page_number]
    before = [window for window in windows if window["page_number"] < page_number]
    return "".join(window["full_text"] for window in on_page or before[-1:])


def test_paged_corpus_stores_the_windows_the_page_text_is_read_from(paged_corpus):
    assert sorted({w[DOCUMENT_ID_FIELD] for w in paged_corpus["windows"]}) == [
        "SURVEY",
        "deck",
        "ledger",
        "survey",
    ]
    for document_id, text in paged_corpus["texts"].items():
        assert (
            "".join(w["full_text"] for w in _windows_of(paged_corpus, document_id))
            == text
        )
    assert paged_corpus["texts"]["deck"] == DECK_TEXT
    # One window holds the whole deck, so no window begins on its third page.
    assert [
        (w["chunk_index"], w["page_number"]) for w in _windows_of(paged_corpus, "deck")
    ] == [(0, 1)]
    # More windows begin on the ledger's second page than one read returns.
    ledger_pages = [w["page_number"] for w in _windows_of(paged_corpus, "ledger")]
    assert ledger_pages[0] == 1
    assert ledger_pages[1:] == [2] * (len(ledger_pages) - 1)
    assert len(ledger_pages) - 1 > PAGE_TEXT_READ_ROWS
    # A window begins on each page of the survey.
    assert sorted({w["page_number"] for w in _windows_of(paged_corpus, "survey")}) == [
        1,
        2,
        3,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", list(PAGE_QUERIES))
async def test_a_document_found_by_its_page_carries_the_text_of_that_page(
    paged_agent, paged_corpus, query
):
    asked, asked_page = PAGE_QUERIES[query]

    results = await paged_agent.search_documents(query, strategy="visual", limit=5)

    found = {r.document_id: r for r in results}
    assert sorted(found) == ["SURVEY", "deck", "ledger", PAGE_ONLY_DOCUMENT, "survey"]
    assert results[0].document_id == asked
    assert found[asked].page_number == asked_page
    assert {
        r.document_id: (r.content_preview, r.metadata, r.similarity) for r in results
    } == {
        **{
            document_id: (
                _page_text(paged_corpus, document_id, found[document_id].page_number)[
                    :200
                ],
                {
                    "full_text": _page_text(
                        paged_corpus, document_id, found[document_id].page_number
                    ),
                    "section_headings": "",
                },
                None,
            )
            for document_id in PAGED_DOCUMENTS
        },
        PAGE_ONLY_DOCUMENT: ("", {}, None),
    }


@pytest.mark.asyncio
async def test_page_text_is_the_exact_text_of_the_found_page(paged_agent, paged_corpus):
    texts = paged_corpus["texts"]
    found = {}
    for query, (asked, _) in PAGE_QUERIES.items():
        results = await paged_agent.search_documents(query, strategy="visual", limit=1)
        assert [r.document_id for r in results] == [asked]
        found[asked] = results[0].metadata["full_text"]

    survey_windows = _windows_of(paged_corpus, "survey")
    second_page = [w for w in survey_windows if w["page_number"] == 2]
    assert (
        found["survey"]
        == texts["survey"][second_page[0]["chunk_start"] : second_page[-1]["chunk_end"]]
    )
    assert found["survey"].count("was walked northward") == sum(
        w["full_text"].count("was walked northward") for w in second_page
    )
    # A page no window begins on takes the window it lies in.
    assert found["deck"] == DECK_TEXT
    # Every window of a long page, in reading order.
    first_window = _windows_of(paged_corpus, "ledger")[0]
    assert found["ledger"] == texts["ledger"][first_window["chunk_end"] :]
    assert found["ledger"].endswith(
        "Entry 219 records a payment of 2847 crowns to the salt works."
    )
    # A document whose id differs in case only keeps its own text.
    assert found["SURVEY"] == (
        "Bird Census\nWardens ringed forty terns on the shingle spit."
    )


@pytest.mark.asyncio
async def test_the_answer_writer_reads_the_page_text_of_a_page_hit(
    paged_agent, paged_corpus
):
    query = "the fish market moves to the north quay"
    results = await paged_agent.search_documents(query, strategy="visual", limit=5)
    hits = [{"source": "document", **result.model_dump()} for result in results]
    by_id = {result.document_id: result for result in results}

    items = found_items(hits)

    assert items == [
        FoundItem(
            source="document",
            title=f"{result.document_id}.pdf",
            text=(
                ""
                if result.document_id == PAGE_ONLY_DOCUMENT
                else _page_text(paged_corpus, result.document_id, result.page_number)
            ),
        )
        for result in results
    ]
    lines = found_lines(items, ANSWER_ITEM_TEXT_CHARS)
    assert lines[0] == (
        "[1] document: deck.pdf - Harbour District Review Ferry ridership rose "
        "nine percent this spring. The fish market moves to the north quay in "
        "June. Dredging of the outer channel starts in autumn."
    )
    notice = [r.document_id for r in results].index(PAGE_ONLY_DOCUMENT) + 1
    assert lines[notice - 1] == f"[{notice}] document: {PAGE_ONLY_DOCUMENT}.pdf"
    assert by_id["deck"].page_number == 3


@pytest.mark.asyncio
async def test_a_document_the_text_search_found_keeps_that_window(
    paged_agent, paged_corpus
):
    query = "the fish market moves to the north quay"
    best = dict(_best_windows(paged_corpus, paged_agent, query))
    assert sorted(best) == ["SURVEY", "deck", "ledger", "survey"]

    results = await paged_agent.search_documents(query, strategy="hybrid", limit=5)

    assert {r.document_id: r.metadata for r in results} == {
        **{
            document_id: {
                "full_text": hit["fields"]["full_text"],
                "section_headings": hit["fields"].get("section_headings", ""),
            }
            for document_id, hit in best.items()
        },
        PAGE_ONLY_DOCUMENT: {},
    }


@pytest.mark.asyncio
async def test_concurrent_page_searches_each_carry_their_own_page_text(
    paged_corpus, config_manager, monkeypatch
):
    """Eight page searches in flight on one agent, their page text reads
    started together: each carries the text of the pages it found."""
    agent = _agent(paged_corpus["http_port"], config_manager, tenant=PAGED_TENANT)
    queries = list(PAGE_QUERIES) * 2
    barrier = asyncio.Barrier(len(queries))
    add_page_text = agent._add_page_text
    together = []

    async def after_all_arrive(results):
        await asyncio.wait_for(barrier.wait(), timeout=120)
        together.append([r.document_id for r in results])
        return await add_page_text(results)

    monkeypatch.setattr(agent, "_add_page_text", after_all_arrive)

    batches = await asyncio.gather(
        *(
            agent.search_documents(query, strategy="visual", limit=1)
            for query in queries
        )
    )

    assert sorted(together) == sorted(
        [[asked] for asked, _ in PAGE_QUERIES.values()] * 2
    )
    assert [
        [(r.document_id, r.page_number, r.metadata) for r in batch] for batch in batches
    ] == [
        [
            (
                asked,
                page,
                {
                    "full_text": _page_text(paged_corpus, asked, page),
                    "section_headings": "",
                },
            )
        ]
        for asked, page in (PAGE_QUERIES[query] for query in queries)
    ]


@pytest.mark.asyncio
async def test_a_page_text_read_vespa_refuses_fails_the_search(
    paged_corpus, config_manager
):
    """The page search answers and the read of the text index is refused (the
    tenant's registry names a text schema Vespa does not hold): the search
    raises, naming the page, and returns no page as one without text."""
    config = get_config(SYSTEM_TENANT_ID, config_manager)
    http_port = paged_corpus["http_port"]
    undeployed = "document_text_pplx"
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile=undeployed,
            visual_profile=VISUAL_PROFILE,
            tenant_id=PAGED_TENANT,
            vespa_endpoint=f"http://localhost:{http_port}",
            encoder_config=config,
            deployed_document_schemas=(
                VISUAL_SCHEMA,
                PROFILES[undeployed]["schema_name"],
            ),
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
            config_manager=config_manager,
            backend_type="vespa",
            backend_config={
                "url": "http://localhost",
                "port": http_port,
                "config_port": calculate_config_port(http_port),
                "backend": config.get("backend", {}),
            },
        )
    )

    with pytest.raises(VespaSearchError) as excinfo:
        await agent.search_documents(
            "the fish market moves to the north quay", strategy="visual", limit=1
        )

    assert str(excinfo.value).startswith(
        "Reading the text of page 3 of document 'deck' returned 400: "
    )
    assert schema_full_name(PROFILES[undeployed]["schema_name"], PAGED_TENANT) in str(
        excinfo.value
    )


@pytest.mark.asyncio
async def test_a_tenant_without_a_text_schema_returns_its_pages_without_text(
    paged_corpus, config_manager
):
    agent = _agent(
        paged_corpus["http_port"],
        config_manager,
        tenant=PAGED_TENANT,
        deployed=(VISUAL_SCHEMA,),
    )

    results = await agent.search_documents(
        "the fish market moves to the north quay", strategy="visual", limit=5
    )

    assert [(r.document_id, r.page_number) for r in results][0] == ("deck", 3)
    assert [(r.content_preview, r.metadata) for r in results] == [("", {})] * 5
