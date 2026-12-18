"""The pplx-embed document profile, stored as the model's 8-bit vectors.

The production pipeline reads text files, embeds each text window through a
test-owned pplx-embed endpoint (OpenAI-compatible ``/v1/embeddings``) and
feeds the session's Vespa; the search route ranks them. The endpoint answers
each text by the first word of its window, so it knows which window it was
sent.
"""

from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.http_errors import (
    QUERY_ENCODER_RETRY_AFTER_S,
    QUERY_ENCODER_UNAVAILABLE,
)
from cogniverse_runtime.ingestion.pipeline import PipelineConfig, VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    embedding_generator_impl,
)
from cogniverse_runtime.routers import search as search_router
from tests.ingestion.integration.conftest import telemetry_without_export
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

PROFILE = "document_text_pplx"
REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
SPEC = get_inference_service_spec("pplx_embed")
DIM = SPEC.output_dimension

QUERY = "glacier survey findings"
TEXTS = {
    "alpha": "alpha harbour cranes unload timber at dawn",
    "bravo": "bravo orchard ladders lean against the stone wall",
    "charlie": "charlie the night ferry crosses with forty cars",
    "delta": "delta glacier survey findings from the northern ice field",
    "echo": "echo tide tables for the outer islands",
}
# 1,300 ten-character words: three windows of 5,980, 5,980 and 1,039
# characters, each at most 6,000 with the 11-character context line
# ("ledger.txt" and a newline) it is embedded behind.
LEDGER = "".join(f"lorem{n:04d} " for n in range(1300)).strip()
LEDGER_SPANS = [(0, 5980), (5980, 11960), (11960, 12999)]
# Every value is 0.5 (8-bit 59) except the first NEGATED dimensions, at -0.5
# (8-bit -59). The query negates none, so a text's cosine to it falls with
# the dimensions it negates.
NEGATED = {
    "glacier": 0,  # the query
    "alpha": 1,
    "delta": 2,
    "charlie": 3,
    "bravo": 4,
    "echo": 0,  # the query itself, in another tenant
    "lorem0000": 7,
    "lorem0598": 6,
    "lorem1196": 8,
}


def _first_word(text: str) -> str:
    """The first word of a window: a document window follows its context
    line, a query has none."""
    return text.split("\n", 1)[-1].split()[0]


def _float_vector(first_word: str) -> list[float]:
    vector = [0.5] * DIM
    for dim in range(NEGATED[first_word]):
        vector[dim] = -0.5
    return vector


def _stored_vector(first_word: str) -> list[int]:
    return [-59] * NEGATED[first_word] + [59] * (DIM - NEGATED[first_word])


class _Pplx:
    """A pplx-embed endpoint answering each text by its window's first word. ``fail``
    names first words answered 503; a text starting ``overlong`` is refused
    with vLLM's 400; ``gate``, when set, holds every request until that many
    are waiting."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, list[str]]] = []
        self.fail: set[str] = set()
        self.gate: threading.Barrier | None = None
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = owner._answer(body)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _answer(self, body: dict) -> tuple[int, dict]:
        texts = body["input"]
        with self._lock:
            self.requests.append((body["model"], texts))
        if self.gate is not None:
            self.gate.wait()
        first_words = [_first_word(text) for text in texts]
        if "overlong" in first_words:
            return 400, {
                "error": {
                    "message": "This model's maximum context length is 8192 tokens.",
                    "type": "BadRequestError",
                    "code": 400,
                }
            }
        if set(first_words) & self.fail:
            return 503, {"error": "pplx busy"}
        return 200, {
            "data": [
                {"index": index, "embedding": _float_vector(word)}
                for index, word in enumerate(first_words)
            ]
        }

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@contextmanager
def _pplx():
    endpoint = _Pplx()
    try:
        yield endpoint
    finally:
        endpoint.close()


def _config_manager(shared_vespa, endpoint: str):
    return make_config_manager(
        shared_vespa, inference_service_urls={"pplx_embed": endpoint}
    )


def _shipped_profile() -> dict:
    shipped = json.loads((REPO / "configs" / "config.json").read_text())
    return shipped["backend"]["profiles"][PROFILE]


def _pipeline(shared_vespa, tenant: str, endpoint: str) -> VideoIngestionPipeline:
    """The production pipeline for the shipped profile, its embedding service
    resolved to ``endpoint`` as the runtime resolves it."""
    config_manager = _config_manager(shared_vespa, endpoint)
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=PROFILE,
        config_manager=config_manager,
    )
    return VideoIngestionPipeline(
        tenant_id=tenant,
        schema_name=PROFILE,
        config=PipelineConfig(
            extract_keyframes=False,
            transcribe_audio=False,
            generate_descriptions=False,
            generate_embeddings=True,
        ),
        app_config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
                "profiles": {PROFILE: _shipped_profile()},
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


def _stored(shared_vespa, tenant: str) -> dict[str, dict]:
    """Every document the tenant's schema holds: id -> fields, read back from
    the document itself."""
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    schema = schema_full_name(PROFILE, tenant)
    response = requests.post(
        f"{base}/search/",
        json={"yql": f"select * from {schema} where true", "hits": 100},
        timeout=30,
    )
    assert response.status_code == 200, response.text
    root = response.json()["root"]
    assert "errors" not in root, root
    stored = {}
    for hit in root.get("children", []):
        _, namespace, doctype, _, docid = hit["id"].split(":", 4)
        document = requests.get(
            f"{base}/document/v1/{namespace}/{doctype}/docid/{docid}",
            params={"format.tensors": "short-value"},
            timeout=30,
        )
        assert document.status_code == 200, document.text
        stored[docid] = document.json()["fields"]
    return stored


def _wait_for_count(shared_vespa, tenant: str, expected: int) -> None:
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    schema = schema_full_name(PROFILE, tenant)
    count = None
    for _ in range(120):
        root = requests.post(
            f"{base}/search/",
            json={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=30,
        ).json()["root"]
        count = root["fields"]["totalCount"]
        if count == expected:
            return
        threading.Event().wait(0.5)
    pytest.fail(f"{schema} holds {count} documents, expected {expected}")


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("pplx_documents")
    paths = {}
    for name, text in {**TEXTS, "ledger": LEDGER}.items():
        paths[name] = folder / f"{name}.txt"
        paths[name].write_text(text, encoding="utf-8")
    return paths


@pytest.fixture(scope="module")
def corpus(shared_vespa, files):
    """Five documents ingested for one tenant and a sixth for another."""
    tenant = f"pplxdoc{uuid.uuid4().hex[:8]}:unit"
    other = f"pplxother{uuid.uuid4().hex[:8]}:unit"
    with _pplx() as pplx:
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, pplx.url)
            for name in ("alpha", "bravo", "charlie", "delta", "ledger"):
                asyncio.run(pipeline.process_video_async_with_strategies(files[name]))
            other_pipeline = _pipeline(shared_vespa, other, pplx.url)
            asyncio.run(
                other_pipeline.process_video_async_with_strategies(files["echo"])
            )
        _wait_for_count(shared_vespa, tenant, 7)
        _wait_for_count(shared_vespa, other, 1)
        ingest_requests = list(pplx.requests)
        QueryEncoderFactory._encoder_cache.clear()
        try:
            yield {
                "tenant": tenant,
                "other": other,
                "pplx": pplx,
                "ingest_requests": ingest_requests,
            }
        finally:
            QueryEncoderFactory._encoder_cache.clear()


def _client(config_manager):
    app = FastAPI()
    app.include_router(search_router.router, prefix="/search")
    app.dependency_overrides[search_router.get_config_manager_dependency] = lambda: (
        config_manager
    )
    app.dependency_overrides[search_router.get_schema_loader_dependency] = lambda: (
        FilesystemSchemaLoader(SCHEMAS_DIR)
    )
    return TestClient(app)


@pytest.fixture
def client(shared_vespa, corpus):
    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
        with _client(_config_manager(shared_vespa, corpus["pplx"].url)) as test_client:
            yield test_client


def _search(client, tenant: str, **extra) -> list[tuple[str, str]]:
    """Each result's source and the window that represents it, in rank order."""
    response = client.post(
        "/search/",
        json={"query": QUERY, "profile": PROFILE, "tenant_id": tenant, **extra},
    )
    assert response.status_code == 200, response.text
    return [
        (row["source_id"], row["document_id"]) for row in response.json()["results"]
    ]


def test_each_window_is_sent_once_with_no_prompt(corpus):
    ledger_windows = ["ledger.txt\n" + LEDGER[start:end] for start, end in LEDGER_SPANS]

    assert sorted(corpus["ingest_requests"]) == sorted(
        [(SPEC.model_id, [f"{name}.txt\n{text}"]) for name, text in TEXTS.items()]
        + [(SPEC.model_id, ledger_windows)]
    )
    assert [len(window) for window in ledger_windows] == [5991, 5991, 1050]


def test_each_window_is_stored_as_the_models_8bit_values(shared_vespa, corpus):
    stored = _stored(shared_vespa, corpus["tenant"])
    windows = {
        f"{name}_{name}_w0000": (name, TEXTS[name], 0, 1, 0, len(TEXTS[name]))
        for name in ("alpha", "bravo", "charlie", "delta")
    } | {
        f"ledger_ledger_w{index:04d}": (
            "ledger",
            LEDGER[start:end],
            index,
            3,
            start,
            end,
        )
        for index, (start, end) in enumerate(LEDGER_SPANS)
    }

    assert {
        doc_id: (
            fields["document_id"],
            fields["full_text"],
            fields["chunk_index"],
            fields["chunk_count"],
            fields["chunk_start"],
            fields["chunk_end"],
            fields["document_title"],
            fields["document_type"],
            fields["page_number"],
            fields["page_count"],
        )
        for doc_id, fields in stored.items()
    } == {
        doc_id: (*window, f"{window[0]}.txt", "txt", 1, 1)
        for doc_id, window in windows.items()
    }
    assert {doc_id: fields["embedding"] for doc_id, fields in stored.items()} == {
        doc_id: _stored_vector(window[1].split()[0])
        for doc_id, window in windows.items()
    }
    assert {name for fields in stored.values() for name in fields} == {
        "chunk_count",
        "chunk_end",
        "chunk_index",
        "chunk_start",
        "creation_timestamp",
        "document_id",
        "document_path",
        "document_title",
        "document_type",
        "embedding",
        "full_text",
        "page_count",
        "page_number",
    }


def test_8bit_search_orders_sources_by_cosine(client, corpus):
    by_cosine = [
        ("alpha", "alpha_alpha_w0000"),
        ("delta", "delta_delta_w0000"),
        ("charlie", "charlie_charlie_w0000"),
        ("bravo", "bravo_bravo_w0000"),
        ("ledger", "ledger_ledger_w0001"),
    ]

    assert _search(client, corpus["tenant"]) == by_cosine
    assert _search(client, corpus["tenant"], strategy="int8_int8") == by_cosine
    assert _search(client, corpus["tenant"], top_k=2) == by_cosine[:2]


def test_the_query_is_sent_bare(client, corpus):
    sent_before = len(corpus["pplx"].requests)
    _search(client, corpus["tenant"], strategy="int8_int8")

    assert corpus["pplx"].requests[sent_before:] == [(SPEC.model_id, [QUERY])]


def test_text_ranking_finds_the_one_document_with_the_words(client, corpus):
    assert _search(client, corpus["tenant"], strategy="bm25_only") == [
        ("delta", "delta_delta_w0000")
    ]


def test_hybrid_ranking_lifts_the_text_match_above_closer_vectors(client, corpus):
    assert _search(client, corpus["tenant"], strategy="hybrid_int8_bm25") == [
        ("delta", "delta_delta_w0000"),
        ("alpha", "alpha_alpha_w0000"),
        ("charlie", "charlie_charlie_w0000"),
        ("bravo", "bravo_bravo_w0000"),
        ("ledger", "ledger_ledger_w0001"),
    ]


def test_another_tenants_documents_are_never_returned(client, corpus):
    # echo is the query vector itself.
    assert _search(client, corpus["other"]) == [("echo", "echo_echo_w0000")]
    assert "echo" not in [source for source, _ in _search(client, corpus["tenant"])]


def test_searches_in_flight_together_return_what_they_return_alone(client, corpus):
    requests_ = [
        {"strategy": strategy, "top_k": top_k}
        for strategy in ("int8_int8", "hybrid_int8_bm25", "bm25_only")
        for top_k in (1, 5)
    ]
    alone = [_search(client, corpus["tenant"], **request) for request in requests_]
    barrier = threading.Barrier(len(requests_))

    def run(request: dict):
        barrier.wait()
        return _search(client, corpus["tenant"], **request)

    with ThreadPoolExecutor(len(requests_)) as pool:
        together = list(pool.map(run, requests_))

    assert together == alone


def _dead_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_down_embedder_fails_the_search_naming_the_service(shared_vespa, corpus):
    tenant = f"pplxdown{uuid.uuid4().hex[:8]}:unit"
    down = _config_manager(shared_vespa, f"http://127.0.0.1:{_dead_port()}")
    deploy_tenant_schema(
        shared_vespa, tenant_id=tenant, base_schema_name=PROFILE, config_manager=down
    )

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    try:
        with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
            with _client(down) as client:
                response = client.post(
                    "/search/",
                    json={"query": QUERY, "profile": PROFILE, "tenant_id": tenant},
                )
    finally:
        _config_manager(shared_vespa, corpus["pplx"].url)

    assert (response.status_code, response.headers["Retry-After"]) == (
        503,
        str(QUERY_ENCODER_RETRY_AFTER_S),
    )
    assert response.json() == {
        "detail": {
            "error": QUERY_ENCODER_UNAVAILABLE,
            "dependency": "query_encoder",
            "profile": PROFILE,
            "strategy": None,
            "service": "pplx_embed",
            "failure": "InferenceServiceUnavailableError",
            "retry_after_s": QUERY_ENCODER_RETRY_AFTER_S,
            "message": (
                f"The query encoder for profile '{PROFILE}' is unavailable: "
                "inference service 'pplx_embed' did not serve the request "
                "(InferenceServiceUnavailableError). "
                f"Retry after {QUERY_ENCODER_RETRY_AFTER_S}s."
            ),
        }
    }


def _generator(shared_vespa, tenant: str, endpoint: str):
    config_manager = _config_manager(shared_vespa, endpoint)
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=PROFILE,
        config_manager=config_manager,
    )
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        name="vespa",
        tenant_id=tenant,
        config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )
    return embedding_generator_impl.EmbeddingGeneratorImpl(
        {**_shipped_profile(), "remote_inference_url": endpoint},
        backend_client=backend,
    )


def _embed(generator, name: str, text: str):
    return generator.generate_embeddings(
        {
            "video_id": name,
            "video_path": f"/docs/{name}.txt",
            "document_files": [
                {
                    "document_id": name,
                    "path": f"/docs/{name}.txt",
                    "filename": f"{name}.txt",
                    "document_type": "txt",
                    "extracted_text": text,
                }
            ],
        },
        Path(tempfile.gettempdir()),
    )


def test_a_document_that_fails_is_named_and_a_second_run_stores_it(shared_vespa):
    tenant = f"pplxfail{uuid.uuid4().hex[:8]}:unit"
    with _pplx() as pplx:
        generator = _generator(shared_vespa, tenant, pplx.url)
        pplx.fail = {"bravo"}
        kept = _embed(generator, "alpha", TEXTS["alpha"])
        failed = _embed(generator, "bravo", TEXTS["bravo"])
        attempts = [_first_word(texts[0]) for _, texts in pplx.requests]
        after_failure = sorted(_stored(shared_vespa, tenant))
        pplx.fail = set()
        retried = _embed(generator, "bravo", TEXTS["bravo"])

    assert (kept.documents_fed, kept.errors) == (1, [])
    assert [
        (error["segment_id"], error["error_type"], error["error"])
        for error in failed.errors
    ] == [
        (
            "bravo_bravo",
            "HTTPError",
            f'pplx_embed at {pplx.url} failed (503): {{"error": "pplx busy"}}',
        )
    ]
    # A 503 is attempted three times.
    assert attempts == ["alpha", "bravo", "bravo", "bravo"]
    assert (failed.documents_fed, after_failure) == (0, ["alpha_alpha_w0000"])
    assert (retried.documents_fed, retried.errors) == (1, [])
    _wait_for_count(shared_vespa, tenant, 2)
    assert {
        doc_id: fields["embedding"]
        for doc_id, fields in _stored(shared_vespa, tenant).items()
    } == {
        "alpha_alpha_w0000": _stored_vector("alpha"),
        "bravo_bravo_w0000": _stored_vector("bravo"),
    }


def test_a_text_the_model_refuses_fails_its_document_once(shared_vespa):
    tenant = f"pplxlong{uuid.uuid4().hex[:8]}:unit"
    with _pplx() as pplx:
        generator = _generator(shared_vespa, tenant, pplx.url)
        refused = _embed(generator, "overlong", "overlong " * 10)
        sent = list(pplx.requests)

    assert [
        (error["segment_id"], error["error_type"], error["error"])
        for error in refused.errors
    ] == [
        (
            "overlong_overlong",
            "ValueError",
            f"pplx_embed at {pplx.url} rejected the request (400): "
            '{"error": {"message": "This model\'s maximum context length is 8192 '
            'tokens.", "type": "BadRequestError", "code": 400}}',
        )
    ]
    assert (refused.documents_fed, len(sent), _stored(shared_vespa, tenant)) == (
        0,
        1,
        {},
    )


def test_four_documents_embedded_at_once_each_keep_their_own_vector(shared_vespa):
    tenant = f"pplxsame{uuid.uuid4().hex[:8]}:unit"
    names = ["alpha", "bravo", "charlie", "delta"]
    with _pplx() as pplx:
        generator = _generator(shared_vespa, tenant, pplx.url)
        # Every request waits until all four are in flight.
        pplx.gate = threading.Barrier(4, timeout=120)

        def run(name: str):
            result = _embed(generator, name, TEXTS[name])
            return result.documents_fed, result.errors

        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(run, names))

    assert outcomes == [(1, [])] * 4
    _wait_for_count(shared_vespa, tenant, 4)
    assert {
        doc_id: fields["embedding"]
        for doc_id, fields in _stored(shared_vespa, tenant).items()
    } == {f"{name}_{name}_w0000": _stored_vector(name) for name in names}
