"""The EmbeddingGemma 2 document page profile: one vector per PDF page.

The production pipeline renders each page of a generated PDF, embeds it
through a test-owned EmbeddingGemma 2 endpoint (OpenAI-compatible
``/v1/embeddings``) and feeds the session's Vespa; the search route ranks the
pages. Every page is one colour, so the endpoint knows which page it was sent
from the image alone.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from cogniverse_core.common.models.model_loaders import OMNI_QUERY_PROMPT
from cogniverse_core.query.encoders import (
    EncoderUnavailableError,
    QueryEncoderFactory,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.unified_config import BackendConfig
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.http_errors import (
    QUERY_ENCODER_RETRY_AFTER_S,
    QUERY_ENCODER_UNAVAILABLE,
)
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
from cogniverse_runtime.routers import search as search_router
from tests.ingestion.integration.conftest import telemetry_without_export
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

PROFILE = "document_embeddinggemma2_sv"
REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
DIM = get_inference_service_spec("vllm_omni_embed").output_dimension

# document -> the colour of each of its pages, in page order
DOCUMENTS = {
    "atlas": [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
    "ledger": [(255, 255, 0), (0, 255, 255)],
    "reef": [(255, 0, 255)],
}
# The query is positive in every dimension, so a page's Hamming distance from
# it is the number of dimensions the page negates, and the float query over
# the stored bits costs it twice the query's weight in each of them.
QUERY = "the blue lagoon chart"
QUERY_WEIGHTS = {0: 5.0, 4: 0.1, 5: 0.1, 6: 0.1}
NEGATED = {
    ("atlas", 1): [0],  # distance 1, costs 10
    ("atlas", 2): [1, 2],  # distance 2, costs 4
    ("atlas", 3): [4, 5, 6],  # distance 3, costs 0.6
    ("ledger", 1): [1, 2, 3, 7],  # distance 4, costs 8
    ("ledger", 2): [1, 2, 3, 7, 8, 9],  # distance 6, costs 12
    ("reef", 1): [],  # the query itself, in another tenant
}
PAGE_OF_COLOUR = {
    colour: (name, number)
    for name, colours in DOCUMENTS.items()
    for number, colour in enumerate(colours, 1)
}


def _query_vector() -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    for dim, weight in QUERY_WEIGHTS.items():
        vector[dim] = weight
    return vector / np.linalg.norm(vector)


def _page_vector(page: tuple[str, int]) -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    vector[NEGATED[page]] = -1.0
    return vector / np.linalg.norm(vector)


def _sign_bits(vector: np.ndarray) -> list[int]:
    return np.packbits(vector > 0).astype(np.int8).tolist()


def _make_pdf(folder: Path, name: str) -> Path:
    pages = [Image.new("RGB", (240, 320), colour) for colour in DOCUMENTS[name]]
    path = folder / f"{name}.pdf"
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:])
    return path


def _page_of(image_bytes: bytes) -> tuple[str, int]:
    """Which page this image is: the one whose colour its centre is nearest."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = image.convert("RGB")
        pixel = rgb.getpixel((rgb.width // 2, rgb.height // 2))
    colour = min(
        PAGE_OF_COLOUR,
        key=lambda known: sum((a - b) ** 2 for a, b in zip(known, pixel)),
    )
    return PAGE_OF_COLOUR[colour]


class _Omni:
    """An EmbeddingGemma 2 endpoint answering each page and the query with its
    own vector. ``fail`` names pages answered 503."""

    def __init__(self) -> None:
        self.pages: list[tuple[str, int]] = []
        self.fail: set[tuple[str, int]] = set()
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = owner._answer(body["messages"][0]["content"])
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

    def _answer(self, content: list[dict]) -> tuple[int, dict]:
        types = [part["type"] for part in content]
        if types == ["text"]:
            text = content[0]["text"]
            if text != f"{OMNI_QUERY_PROMPT}{QUERY}":
                return 400, {"error": f"unexpected query text {text!r}"}
            return 200, {"data": [{"embedding": _query_vector().tolist()}]}
        if types != ["image_url"]:
            return 400, {"error": f"unexpected content parts {types}"}
        page = _page_of(base64.b64decode(content[0]["image_url"]["url"].split(",")[1]))
        with self._lock:
            self.pages.append(page)
        if page in self.fail:
            return 503, {"error": "omni embed overloaded"}
        return 200, {"data": [{"embedding": _page_vector(page).tolist()}]}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@contextmanager
def _omni():
    endpoint = _Omni()
    try:
        yield endpoint
    finally:
        endpoint.close()


def _config_manager(shared_vespa, endpoint: str):
    """A ConfigManager resolving the embedder to ``endpoint``. The shared
    search backend holds the manager it was built with, so the next search
    builds its own."""
    BackendRegistry._backend_instances.clear()
    return make_config_manager(
        shared_vespa, inference_service_urls={"vllm_omni_embed": endpoint}
    )


def _shipped() -> dict:
    return json.loads((REPO / "configs" / "config.json").read_text())


def _pipeline(shared_vespa, tenant: str, endpoint: str) -> VideoIngestionPipeline:
    """The production pipeline for the shipped profile, built as the ingestion
    worker builds it, its embedding service resolving to ``endpoint``."""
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
        app_config={
            "pipeline_config": _shipped()["pipeline_config"],
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
                "profiles": {PROFILE: _shipped()["backend"]["profiles"][PROFILE]},
            },
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


def _stored(shared_vespa, tenant: str) -> list[dict]:
    """Every page the tenant's schema holds, read back from the document."""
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
    stored = []
    for hit in root.get("children", []):
        _, namespace, doctype, _, docid = hit["id"].split(":", 4)
        document = requests.get(
            f"{base}/document/v1/{namespace}/{doctype}/docid/{docid}",
            params={"format.tensors": "short-value"},
            timeout=30,
        )
        assert document.status_code == 200, document.text
        stored.append(document.json()["fields"])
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
def pdfs(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("page_pdfs")
    return {name: _make_pdf(folder, name) for name in DOCUMENTS}


@pytest.fixture(scope="module")
def corpus(shared_vespa, pdfs):
    """Two PDFs ingested for one tenant and a third for another."""
    tenant = f"docpage{uuid.uuid4().hex[:8]}:unit"
    other = f"docpageother{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, omni.url)
            for name in ("atlas", "ledger"):
                asyncio.run(pipeline.process_video_async_with_strategies(pdfs[name]))
            other_pipeline = _pipeline(shared_vespa, other, omni.url)
            asyncio.run(
                other_pipeline.process_video_async_with_strategies(pdfs["reef"])
            )
        _wait_for_count(shared_vespa, tenant, 5)
        _wait_for_count(shared_vespa, other, 1)
        for name in (tenant, other):
            _config_manager(shared_vespa, omni.url).set_backend_config(
                BackendConfig(
                    tenant_id=name,
                    default_profiles={"document": {"profile": PROFILE}},
                )
            )
        QueryEncoderFactory._encoder_cache.clear()
        try:
            yield {"tenant": tenant, "other": other, "omni": omni}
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
        with _client(_config_manager(shared_vespa, corpus["omni"].url)) as test_client:
            yield test_client


def _search(client, tenant: str, query: str = QUERY, **extra) -> list[tuple[str, int]]:
    """The (document title, page number) of each result, in rank order."""
    response = client.post(
        "/search/",
        json={"query": query, "profile": PROFILE, "tenant_id": tenant, **extra},
    )
    assert response.status_code == 200, response.text
    return [
        (row["metadata"]["document_title"], row["metadata"]["page_number"])
        for row in response.json()["results"]
    ]


def test_each_page_is_sent_once_as_its_rendered_image(corpus):
    assert sorted(corpus["omni"].pages) == sorted(NEGATED)


def test_a_page_is_stored_with_its_number_and_its_sign_bits_alone(shared_vespa, corpus):
    stored = _stored(shared_vespa, corpus["tenant"])

    assert sorted(
        (
            page["document_title"],
            page["page_number"],
            page["page_count"],
            page["document_type"],
            page["embedding_binary"],
        )
        for page in stored
    ) == sorted(
        (
            f"{name}.pdf",
            number,
            len(DOCUMENTS[name]),
            "pdf",
            _sign_bits(_page_vector((name, number))),
        )
        for name, number in NEGATED
        if name != "reef"
    )
    assert [len(page["embedding_binary"]) for page in stored] == [96] * 5
    assert {name for page in stored for name in page} == {
        "creation_timestamp",
        "document_id",
        "document_path",
        "document_title",
        "document_type",
        "embedding_binary",
        "page_count",
        "page_number",
        "source_url",
    }
    assert len({page["document_id"] for page in stored}) == 2


def test_the_float_query_ranks_each_documents_best_page(client, corpus):
    """Hamming distance alone would put atlas page 1 first; the float query
    re-scores the nearest pages and each document answers with its best."""
    assert _search(client, corpus["tenant"]) == [("atlas.pdf", 3), ("ledger.pdf", 1)]


def test_binary_ranking_alone_orders_by_hamming_distance(client, corpus):
    assert _search(client, corpus["tenant"], strategy="binary_binary") == [
        ("atlas.pdf", 1),
        ("ledger.pdf", 1),
    ]


def test_another_tenants_pages_are_never_returned(client, corpus):
    assert _search(client, corpus["other"]) == [("reef.pdf", 1)]


def test_searches_in_flight_together_return_what_they_return_alone(client, corpus):
    tenants = [corpus["tenant"], corpus["other"]] * 4
    together = threading.Barrier(len(tenants))

    def search(tenant: str) -> list[tuple[str, int]]:
        together.wait(30)
        return _search(client, tenant)

    with ThreadPoolExecutor(len(tenants)) as pool:
        results = list(pool.map(search, tenants))

    assert (
        results
        == [
            [("atlas.pdf", 3), ("ledger.pdf", 1)],
            [("reef.pdf", 1)],
        ]
        * 4
    )


def test_a_page_the_embedder_refuses_fails_naming_it_and_keeps_the_rest(
    shared_vespa, pdfs
):
    tenant = f"docpagefail{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        omni.fail = {("atlas", 2)}
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, omni.url)
            result = asyncio.run(
                pipeline.process_video_async_with_strategies(pdfs["atlas"])
            )
    _wait_for_count(shared_vespa, tenant, 2)

    assert sorted(page["page_number"] for page in _stored(shared_vespa, tenant)) == [
        1,
        3,
    ]
    failures = json.dumps(result, default=str)
    assert "_p2" in failures
    assert "omni embed overloaded" in failures


def test_a_down_embedder_fails_the_search_naming_the_service(shared_vespa, corpus):
    tenant = f"docpagedown{uuid.uuid4().hex[:8]}:unit"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    down = _config_manager(shared_vespa, dead)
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
        _config_manager(shared_vespa, corpus["omni"].url)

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
            "service": "vllm_omni_embed",
            "failure": "InferenceServiceUnavailableError",
            "retry_after_s": QUERY_ENCODER_RETRY_AFTER_S,
            "message": (
                f"The query encoder for profile '{PROFILE}' is unavailable: "
                "inference service 'vllm_omni_embed' did not serve the request "
                "(InferenceServiceUnavailableError). "
                f"Retry after {QUERY_ENCODER_RETRY_AFTER_S}s."
            ),
        }
    }


@contextmanager
def _dispatcher(shared_vespa, endpoint: str):
    """The runtime's dispatcher on the session's Vespa, its embedding service
    resolving to ``endpoint``, with spans kept off any collector."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    config_manager = _config_manager(shared_vespa, endpoint)
    held = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(FilesystemSchemaLoader(SCHEMAS_DIR))
    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()
    registry = MagicMock()
    registry.refresh = AsyncMock()
    try:
        yield AgentDispatcher(
            agent_registry=registry,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
        )
    finally:
        tenant_manager._config_manager, tenant_manager._schema_loader = held
        if telemetry_manager_module._telemetry_manager is installed:
            telemetry_manager_module._telemetry_manager = None
        BackendRegistry._backend_instances.clear()
        QueryEncoderFactory._encoder_cache.clear()


def _pages_found(answer: dict) -> list[tuple]:
    return [
        (
            result["title"],
            result["page_number"],
            result["page_count"],
            result["strategy_used"],
        )
        for result in answer["results"]
    ]


def test_a_dispatched_document_search_reads_the_tenants_page_profile(
    shared_vespa, corpus
):
    """The tenant's document default is this page profile and it holds no text
    pieces, so its document search is the page profile's ranking: each
    document's best page, in order."""
    with _dispatcher(shared_vespa, corpus["omni"].url) as dispatcher:
        answer = asyncio.run(
            dispatcher._execute_document_search_task(QUERY, corpus["tenant"], 5)
        )
        other = asyncio.run(
            dispatcher._execute_document_search_task(QUERY, corpus["other"], 5)
        )

    assert _pages_found(answer) == [
        ("atlas.pdf", 3, 3, "visual"),
        ("ledger.pdf", 1, 2, "visual"),
    ]
    assert _pages_found(other) == [("reef.pdf", 1, 1, "visual")]
    assert (answer["status"], answer["agent"]) == ("success", "document_agent")


def test_a_dispatched_search_for_one_document_returns_the_best_one_alone(
    shared_vespa, corpus
):
    """The shipped second pass retrieves ten times the one document asked
    for; the reply is cut back to it."""
    with _dispatcher(shared_vespa, corpus["omni"].url) as dispatcher:
        answer = asyncio.run(
            dispatcher._execute_document_search_task(QUERY, corpus["tenant"], 1)
        )

    assert _pages_found(answer) == [("atlas.pdf", 3, 3, "visual")]
    assert answer["results_count"] == 1


def test_dispatched_document_searches_together_each_read_their_own_tenant(
    shared_vespa, corpus
):
    tenants = [corpus["tenant"], corpus["other"]] * 3

    async def search_all(dispatcher):
        return await asyncio.gather(
            *(
                dispatcher._execute_document_search_task(QUERY, tenant, 5)
                for tenant in tenants
            )
        )

    with _dispatcher(shared_vespa, corpus["omni"].url) as dispatcher:
        answers = asyncio.run(search_all(dispatcher))

    assert [_pages_found(answer) for answer in answers] == [
        [("atlas.pdf", 3, 3, "visual"), ("ledger.pdf", 1, 2, "visual")],
        [("reef.pdf", 1, 1, "visual")],
    ] * 3


def test_a_dispatched_document_search_fails_naming_a_down_embedder(
    shared_vespa, corpus
):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    try:
        with _dispatcher(shared_vespa, dead) as dispatcher:
            with pytest.raises(EncoderUnavailableError) as failure:
                asyncio.run(
                    dispatcher._execute_document_search_task(QUERY, corpus["tenant"], 5)
                )
    finally:
        _config_manager(shared_vespa, corpus["omni"].url)

    assert type(failure.value) is EncoderUnavailableError
    assert str(failure.value).split(": ConnectionError: ")[0] == (
        f"Query encoder for profile '{PROFILE}' is unavailable — inference "
        f"service 'vllm_omni_embed' at {dead} did not serve the request: "
        f"InferenceServiceUnavailableError: vllm_omni_embed at {dead} did not "
        "answer"
    )


def _drawn_page(draw_on) -> Image.Image:
    page = Image.new("RGB", (480, 640), "white")
    draw_on(ImageDraw.Draw(page))
    return page


def _drawn_pdf(folder: Path, name: str, pages: list[Image.Image]) -> Path:
    path = folder / f"{name}.pdf"
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:])
    return path


@pytest.mark.requires_models
@pytest.mark.slow
def test_the_served_model_finds_the_page_a_query_describes(
    shared_vespa, remote_inference, tmp_path
):
    """The cluster's ``vllm_omni_embed`` embeds three drawn pages of one PDF
    and one of another; each query's own page is its document's answer."""
    endpoint = remote_inference.resolve("vllm_omni_embed").base_url
    shapes = _drawn_pdf(
        tmp_path,
        "shapes",
        [
            _drawn_page(lambda d: d.ellipse((90, 170, 390, 470), fill="red")),
            _drawn_page(
                lambda d: [
                    d.rectangle((60 + 90 * i, 560 - h, 120 + 90 * i, 560), fill="blue")
                    for i, h in enumerate((120, 260, 180, 420))
                ]
            ),
            _drawn_page(
                lambda d: (
                    [
                        d.line((40, y, 440, y), fill="black", width=3)
                        for y in range(80, 600, 40)
                    ]
                    + [
                        d.line((x, 80, x, 560), fill="black", width=3)
                        for x in range(40, 441, 100)
                    ]
                )
            ),
        ],
    )
    stripes = _drawn_pdf(
        tmp_path,
        "stripes",
        [
            _drawn_page(
                lambda d: [
                    d.rectangle((0, y, 480, y + 40), fill="green")
                    for y in range(0, 640, 80)
                ]
            )
        ],
    )
    tenant = f"docpagereal{uuid.uuid4().hex[:8]}:unit"
    with telemetry_without_export():
        pipeline = _pipeline(shared_vespa, tenant, endpoint)
        for pdf in (shapes, stripes):
            asyncio.run(pipeline.process_video_async_with_strategies(pdf))
    _wait_for_count(shared_vespa, tenant, 4)
    QueryEncoderFactory._encoder_cache.clear()

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    try:
        with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
            with _client(_config_manager(shared_vespa, endpoint)) as client:
                found = {
                    query: _search(client, tenant, query=query)
                    for query in (
                        "a large red circle",
                        "a bar chart with blue bars",
                        "an empty table grid of black lines",
                        "horizontal green stripes",
                    )
                }
    finally:
        QueryEncoderFactory._encoder_cache.clear()

    assert {query: rows[0] for query, rows in found.items()} == {
        "a large red circle": ("shapes.pdf", 1),
        "a bar chart with blue bars": ("shapes.pdf", 2),
        "an empty table grid of black lines": ("shapes.pdf", 3),
        "horizontal green stripes": ("stripes.pdf", 1),
    }
    assert {query: len(rows) for query, rows in found.items()} == dict.fromkeys(
        found, 2
    )
