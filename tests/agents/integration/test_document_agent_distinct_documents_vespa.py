"""DocumentAgent returns up to ``limit`` distinct documents from real Vespa.

Ingestion stores a text file as several windows and a PDF as several pages,
each its own Vespa document sharing ``document_id``. The corpus below puts
the top ``limit`` windows (and pages) in fewer than ``limit`` documents, so a
search that asked Vespa for ``limit`` hits and then keyed by ``document_id``
returns fewer documents than asked. Each strategy must instead return the
best ``limit`` documents, each carried by its best window or page.
"""

from __future__ import annotations

import asyncio
import threading
import uuid

import pytest
import requests
from vespa.application import Vespa

import cogniverse_agents.search.vespa_query as vespa_query_module
from cogniverse_agents.document_agent import (
    DOCUMENT_ID_FIELD,
    DocumentAgent,
    DocumentAgentDeps,
)
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    load_raw_schema_json,
    schema_tensor_dim,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

TENANT = "docdistinct_rt"
CONTENT_ID = "corpus7"
TEXT_DIM = schema_tensor_dim("document_text", "embedding")
VISUAL_DIM = schema_tensor_dim("document_visual", "colpali_embedding")
VISUAL_BIN_DIM = schema_tensor_dim("document_visual", "colpali_embedding_binary")
QUERY = "alpha"
QUERY_SCALE = 0.1

# document_id -> per-window embedding scale, in window order. A window's
# score rises with its scale; text is equal across windows so the scale
# alone orders them.
TEXT_WINDOWS = {
    "alpha_doc": [0.30, 0.95, 0.90],
    "bravo_doc": [0.88, 0.20],
    "charlie_doc": [0.50, 0.70],
    "delta_doc": [0.60],
    "echo_doc": [0.10, 0.15],
}
# document_id -> per-page embedding scale, pages numbered from 1.
VISUAL_PAGES = {
    "charlie_doc": [0.93, 0.97, 0.96],
    "alpha_doc": [0.80, 0.40],
    "foxtrot_doc": [0.75],
    "golf_doc": [0.30],
}

TEXT_ORDER = ["alpha_doc", "bravo_doc", "charlie_doc", "delta_doc", "echo_doc"]
VISUAL_ORDER = ["charlie_doc", "alpha_doc", "foxtrot_doc", "golf_doc"]
BEST_WINDOW = {
    "alpha_doc": 1,
    "bravo_doc": 0,
    "charlie_doc": 1,
    "delta_doc": 0,
    "echo_doc": 1,
}
BEST_PAGE = {"charlie_doc": 2, "alpha_doc": 1, "foxtrot_doc": 1, "golf_doc": 1}


def _window_text(document_id: str, window_index: int) -> str:
    return f"alpha passage {document_id[0]} window {window_index}"


def _window_id(document_id: str, window_index: int) -> str:
    return f"{CONTENT_ID}_{document_id}_w{window_index:04d}"


def _page_id(document_id: str, page_number: int) -> str:
    return f"{CONTENT_ID}_{document_id}_p{page_number}"


def _text_feed():
    for document_id, scales in TEXT_WINDOWS.items():
        start = 0
        for window_index, scale in enumerate(scales):
            text = _window_text(document_id, window_index)
            yield {
                "id": _window_id(document_id, window_index),
                "fields": {
                    "document_id": document_id,
                    "document_title": f"{document_id} notes",
                    "document_type": "txt",
                    "document_path": f"/{CONTENT_ID}/{document_id}.txt",
                    "page_count": 1,
                    "full_text": text,
                    "chunk_index": window_index,
                    "chunk_count": len(scales),
                    "chunk_start": start,
                    "chunk_end": start + len(text),
                    "embedding": {"blocks": {"0": [scale] * TEXT_DIM}},
                },
            }
            start += len(text)


def _visual_feed():
    for document_id, scales in VISUAL_PAGES.items():
        for page_index, scale in enumerate(scales):
            page_number = page_index + 1
            yield {
                "id": _page_id(document_id, page_number),
                "fields": {
                    "document_id": document_id,
                    "document_title": f"{document_id} slides",
                    "document_type": "pdf",
                    "document_path": f"/{CONTENT_ID}/{document_id}.pdf",
                    "page_number": page_number,
                    "page_count": len(scales),
                    "colpali_embedding": {"blocks": {"0": [scale] * VISUAL_DIM}},
                    # packbits of an all-positive vector: every byte 0xFF.
                    "colpali_embedding_binary": {
                        "blocks": {"0": [-1] * VISUAL_BIN_DIM}
                    },
                },
            }


def _feed(app: Vespa, schema: str, docs: list[dict]) -> None:
    failures: list[str] = []

    def _callback(response, doc_id):
        if not response.is_successful():
            failures.append(f"{doc_id}: {response.get_json()}")

    app.feed_iterable(docs, schema=schema, namespace=TENANT, callback=_callback)
    assert failures == []


def _visible_ids(http_port: int, schema: str) -> list[str]:
    response = requests.post(
        f"http://localhost:{http_port}/search/",
        json={
            "yql": f"select * from {schema} where true",
            "model.restrict": schema,
            "hits": 100,
        },
        timeout=15,
    )
    assert response.status_code == 200, response.text[:300]
    return sorted(
        hit["id"].rsplit("::", 1)[1]
        for hit in response.json()["root"].get("children", [])
    )


@pytest.fixture(scope="module")
def corpus(shared_vespa):
    text_schema = deploy_tenant_schema(
        shared_vespa, tenant_id=TENANT, base_schema_name="document_text"
    )
    visual_schema = deploy_tenant_schema(
        shared_vespa, tenant_id=TENANT, base_schema_name="document_visual"
    )
    http_port = shared_vespa["http_port"]
    app = Vespa(url="http://localhost", port=http_port)
    text_docs = list(_text_feed())
    visual_docs = list(_visual_feed())
    _feed(app, text_schema, text_docs)
    _feed(app, visual_schema, visual_docs)

    expected_text = sorted(doc["id"] for doc in text_docs)
    expected_visual = sorted(doc["id"] for doc in visual_docs)
    for _ in range(60):
        if (
            _visible_ids(http_port, text_schema) == expected_text
            and _visible_ids(http_port, visual_schema) == expected_visual
        ):
            break
        threading.Event().wait(0.5)
    assert _visible_ids(http_port, text_schema) == expected_text
    assert _visible_ids(http_port, visual_schema) == expected_visual

    yield {
        "http_port": http_port,
        "text_schema": text_schema,
        "visual_schema": visual_schema,
    }

    for doc in text_docs:
        app.delete_data(schema=text_schema, data_id=doc["id"], namespace=TENANT)
    for doc in visual_docs:
        app.delete_data(schema=visual_schema, data_id=doc["id"], namespace=TENANT)


class _FixedQueryEncoder:
    """One query token of ``QUERY_SCALE`` in every dimension of ``dim``."""

    def __init__(self, dim: int):
        self._dim = dim

    def encode(self, query: str):
        import numpy as np

        return np.full((1, self._dim), QUERY_SCALE, dtype=np.float32)


def _agent(http_port: int) -> DocumentAgent:
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            tenant_id=TENANT,
            vespa_endpoint=f"http://localhost:{http_port}",
            deployed_document_schemas=("document_text", "document_visual"),
        )
    )
    agent._text_query_encoder = _FixedQueryEncoder(TEXT_DIM)
    agent._query_encoder = _FixedQueryEncoder(VISUAL_DIM)
    return agent


@pytest.fixture
def agent(corpus) -> DocumentAgent:
    return _agent(corpus["http_port"])


def _ungrouped_scores(corpus, strategy: str) -> dict[str, float]:
    """Every window's (or page's) score from a plain, ungrouped query."""
    schema = corpus[f"{strategy}_schema"]
    dim = TEXT_DIM if strategy == "text" else VISUAL_DIM
    params = {
        "model.restrict": schema,
        "hits": 100,
        "input.query(qt)": {"0": [QUERY_SCALE] * dim},
    }
    if strategy == "text":
        params.update(
            yql=f"select * from {schema} where userQuery()",
            query=QUERY,
            **{"ranking.profile": "hybrid_float_bm25"},
        )
    else:
        params.update(
            yql=f"select * from {schema} where true",
            **{
                "ranking.profile": "phased",
                "input.query(qtb)": {"0": [-1] * VISUAL_BIN_DIM},
            },
        )
    response = requests.post(
        f"http://localhost:{corpus['http_port']}/search/", json=params, timeout=15
    )
    assert response.status_code == 200, response.text[:300]
    return {
        hit["id"].rsplit("::", 1)[1]: hit["relevance"]
        for hit in response.json()["root"]["children"]
    }


def test_agent_groups_by_each_document_schema_identity_field():
    for base in ("document_text", "document_visual"):
        assert load_raw_schema_json(base)["document_mapping"]["id"] == (
            DOCUMENT_ID_FIELD
        )


def test_corpus_puts_top_windows_and_pages_in_fewer_documents(corpus):
    text_scores = _ungrouped_scores(corpus, "text")
    top_windows = sorted(text_scores, key=lambda doc_id: -text_scores[doc_id])[:3]
    assert top_windows == [
        _window_id("alpha_doc", 1),
        _window_id("alpha_doc", 2),
        _window_id("bravo_doc", 0),
    ]
    visual_scores = _ungrouped_scores(corpus, "visual")
    top_pages = sorted(visual_scores, key=lambda doc_id: -visual_scores[doc_id])[:3]
    assert top_pages == [
        _page_id("charlie_doc", 2),
        _page_id("charlie_doc", 3),
        _page_id("charlie_doc", 1),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 10])
async def test_text_returns_limit_distinct_documents_by_best_window(
    agent, corpus, limit
):
    scores = _ungrouped_scores(corpus, "text")
    results = await agent.search_documents(QUERY, strategy="text", limit=limit)

    assert [r.document_id for r in results] == TEXT_ORDER[:limit]
    assert [r.relevance_score for r in results] == [
        scores[_window_id(doc, BEST_WINDOW[doc])] for doc in TEXT_ORDER[:limit]
    ]
    assert [r.content_preview for r in results] == [
        _window_text(doc, BEST_WINDOW[doc]) for doc in TEXT_ORDER[:limit]
    ]
    assert [
        (r.document_url, r.title, r.document_type, r.strategy_used) for r in results
    ] == [
        (f"/{CONTENT_ID}/{doc}.txt", f"{doc} notes", "txt", "text")
        for doc in TEXT_ORDER[:limit]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 10])
async def test_visual_returns_limit_distinct_documents_by_best_page(
    agent, corpus, limit
):
    scores = _ungrouped_scores(corpus, "visual")
    results = await agent.search_documents(QUERY, strategy="visual", limit=limit)

    assert [r.document_id for r in results] == VISUAL_ORDER[:limit]
    assert [(r.page_number, r.relevance_score) for r in results] == [
        (BEST_PAGE[doc], scores[_page_id(doc, BEST_PAGE[doc])])
        for doc in VISUAL_ORDER[:limit]
    ]
    assert [
        (r.document_url, r.title, r.page_count, r.strategy_used) for r in results
    ] == [
        (
            f"/{CONTENT_ID}/{doc}.pdf",
            f"{doc} slides",
            len(VISUAL_PAGES[doc]),
            "visual",
        )
        for doc in VISUAL_ORDER[:limit]
    ]


@pytest.mark.asyncio
async def test_hybrid_fuses_per_document_rankings(agent):
    results = await agent.search_documents(QUERY, strategy="hybrid", limit=3)

    # visual [charlie, alpha, foxtrot] and text [alpha, bravo, charlie]
    assert [(r.document_id, r.relevance_score) for r in results] == [
        ("alpha_doc", 1 / 62 + 1 / 61),
        ("charlie_doc", 1 / 61 + 1 / 63),
        ("bravo_doc", 1 / 62),
    ]
    assert [(r.strategy_used, r.page_number) for r in results] == [
        ("hybrid", 1),
        ("hybrid", 2),
        ("hybrid", None),
    ]


@pytest.mark.asyncio
async def test_text_query_matching_no_window_returns_no_documents(agent):
    assert await agent.search_documents("zulu", strategy="text", limit=3) == []


@pytest.mark.asyncio
async def test_hybrid_with_limit_two_keeps_two_documents(agent):
    results = await agent.search_documents(QUERY, strategy="hybrid", limit=2)

    # visual [charlie, alpha] and text [alpha, bravo]
    assert [(r.document_id, r.relevance_score) for r in results] == [
        ("alpha_doc", 1 / 62 + 1 / 61),
        ("charlie_doc", 1 / 61),
    ]


@pytest.mark.asyncio
async def test_concurrent_searches_each_get_their_own_documents(corpus, monkeypatch):
    """Twelve searches in flight on one agent at once each get exactly the
    documents their own strategy and limit select."""
    requests_in_flight = 14  # 10 single-strategy + 2 hybrid (two posts each)
    barrier = threading.Barrier(requests_in_flight, timeout=60)
    real_post = vespa_query_module.vespa_search_post

    def _post_after_all_arrive(endpoint, params, timeout=10.0):
        barrier.wait()
        return real_post(endpoint, params, timeout)

    monkeypatch.setattr(vespa_query_module, "vespa_search_post", _post_after_all_arrive)
    agent = _agent(corpus["http_port"])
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
            3: ["alpha_doc", "charlie_doc", "bravo_doc"],
            2: ["alpha_doc", "charlie_doc"],
        }[limit]
        for strategy, limit in calls
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["text", "visual", "hybrid"])
async def test_vespa_down_raises_with_the_endpoint(strategy):
    dead_port = 29071
    agent = _agent(dead_port)

    with pytest.raises(requests.ConnectionError) as excinfo:
        await agent.search_documents(QUERY, strategy=strategy, limit=3)

    assert f"port={dead_port}" in str(excinfo.value)


@pytest.mark.asyncio
async def test_undeployed_tenant_schema_raises_the_vespa_error(corpus):
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            tenant_id=f"docdistinct_missing{uuid.uuid4().hex[:6]}",
            vespa_endpoint=f"http://localhost:{corpus['http_port']}",
            deployed_document_schemas=("document_text",),
        )
    )
    agent._text_query_encoder = _FixedQueryEncoder(TEXT_DIM)

    with pytest.raises(vespa_query_module.VespaSearchError) as excinfo:
        await agent.search_documents(QUERY, strategy="text", limit=3)

    assert str(excinfo.value).startswith("Vespa search returned 400: ")
