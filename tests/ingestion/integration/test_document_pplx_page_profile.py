"""The pplx page profile: one vector per horizontal band of each PDF page.

The production pipeline renders each page of a generated PDF, embeds it
through a test-owned ``pplx_page_embed`` endpoint (``/v1/embeddings``) and
feeds the session's Vespa; the search route and the document agent rank the
pages by their best band. Every page is one colour, so the endpoint knows
which page it was sent from the image alone.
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
from unittest.mock import patch

import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from cogniverse_agents.document_agent import DocumentAgent, DocumentAgentDeps
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.common.utils.circuit_breaker import CircuitOpenError
from cogniverse_core.query.encoders import (
    EncoderUnavailableError,
    QueryEncoderFactory,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.config.utils import get_config
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.http_errors import (
    QUERY_ENCODER_RETRY_AFTER_S,
    QUERY_ENCODER_UNAVAILABLE,
)
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
from cogniverse_runtime.routers import search as search_router
from tests.ingestion.integration.conftest import telemetry_without_export
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

PROFILE = "document_pplx_page_mv"
SERVICE = "pplx_page_embed"
REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
SPEC = get_inference_service_spec(SERVICE)
DIM = SPEC.output_dimension
BANDS = json.loads((REPO / "configs" / "config.json").read_text())["backend"][
    "profiles"
][PROFILE]["model_config"]["bands"]

# document -> the colour of each of its pages, in page order
DOCUMENTS = {
    "atlas": [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
    "ledger": [(255, 255, 0), (0, 255, 255)],
    "reef": [(255, 0, 255)],
}
# The query is positive in every dimension, so a band's Hamming distance from
# it is the number of dimensions the band negates, and the 8-bit query over
# the stored bits costs it twice the query's weight in each of them.
QUERY = "the blue lagoon chart"
QUERY_WEIGHTS = {0: 100}
FAR = list(range(100, 400))  # distance 300, costs 600
# page -> the dimensions each of its bands negates, top band first
NEGATED = {
    # Its sixth band alone is near: distance 1, costs 200.
    ("atlas", 1): [FAR] * 5 + [[0]] + [FAR] * 2,
    ("atlas", 2): [[1, 2]] * 8,  # distance 2, costs 4
    # Its top band alone is near: distance 3, costs 6.
    ("atlas", 3): [[4, 5, 6]] + [FAR] * 7,
    ("ledger", 1): [[1, 2, 3, 7]] * 8,  # distance 4, costs 8
    # A page the model returns two bands for: distance 6, costs 12.
    ("ledger", 2): [[1, 2, 3, 7, 8, 9]] * 2,
    ("reef", 1): [[]] * 8,  # the query itself, in another tenant
}
PAGE_OF_COLOUR = {
    colour: (name, number)
    for name, colours in DOCUMENTS.items()
    for number, colour in enumerate(colours, 1)
}


def _query_vector() -> list[int]:
    vector = [1] * DIM
    for dim, weight in QUERY_WEIGHTS.items():
        vector[dim] = weight
    return vector


def _band_vector(negated: list[int]) -> list[int]:
    vector = np.full(DIM, 5, dtype=np.int64)
    vector[negated] = -5
    return vector.tolist()


def _sign_bits(negated: list[int]) -> list[int]:
    return np.packbits(np.array(_band_vector(negated)) > 0).astype(np.int8).tolist()


def _hamming_score(distance: int) -> float:
    return 1 - 2 * distance / DIM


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


def _rows(vectors: list[list[int]]) -> dict:
    return {
        "data": [
            {"index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ]
    }


class _PageEmbedder:
    """A ``pplx_page_embed`` endpoint answering each page with its band
    vectors and the query with its own. ``fail`` names pages answered 503."""

    def __init__(self) -> None:
        self.pages: list[tuple[str, int, int]] = []
        self.queries: list[dict] = []
        self.fail: set[tuple[str, int]] = set()
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = owner._answer(self.path, body)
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

    def _answer(self, path: str, body: dict) -> tuple[int, dict]:
        if path != "/v1/embeddings" or body.get("model") != SPEC.model_id:
            return 400, {"error": f"unexpected request {path} {body.get('model')!r}"}
        if "input" in body:
            with self._lock:
                self.queries.append(body)
            if body != {"model": SPEC.model_id, "input": [QUERY]}:
                return 400, {"error": f"unexpected query body {body!r}"}
            return 200, _rows([_query_vector()])
        if set(body) != {"model", "messages", "bands"}:
            return 400, {"error": f"unexpected body keys {sorted(body)}"}
        (message,) = body["messages"]
        (part,) = message["content"]
        if message["role"] != "user" or part["type"] != "image_url":
            return 400, {"error": "unexpected message"}
        header, encoded = part["image_url"]["url"].split(",", 1)
        if header != "data:image/png;base64":
            return 400, {"error": f"unexpected image header {header!r}"}
        page = _page_of(base64.b64decode(encoded))
        with self._lock:
            self.pages.append((*page, body["bands"]))
        if page in self.fail:
            return 503, {"error": "page embedder overloaded"}
        return 200, _rows([_band_vector(negated) for negated in NEGATED[page]])

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@contextmanager
def _embedder():
    endpoint = _PageEmbedder()
    try:
        yield endpoint
    finally:
        endpoint.close()


def _config_manager(shared_vespa, endpoint: str):
    """A ConfigManager resolving the page service to ``endpoint``. The shared
    search backend holds the manager it was built with, so the next search
    builds its own."""
    BackendRegistry._backend_instances.clear()
    return make_config_manager(shared_vespa, inference_service_urls={SERVICE: endpoint})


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
    with _embedder() as embedder:
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, embedder.url)
            for name in ("atlas", "ledger"):
                asyncio.run(pipeline.process_video_async_with_strategies(pdfs[name]))
            other_pipeline = _pipeline(shared_vespa, other, embedder.url)
            asyncio.run(
                other_pipeline.process_video_async_with_strategies(pdfs["reef"])
            )
        _wait_for_count(shared_vespa, tenant, 5)
        _wait_for_count(shared_vespa, other, 1)
        QueryEncoderFactory._encoder_cache.clear()
        try:
            yield {"tenant": tenant, "other": other, "embedder": embedder}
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
        with _client(
            _config_manager(shared_vespa, corpus["embedder"].url)
        ) as test_client:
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


def test_each_page_is_sent_once_as_its_rendered_image_for_the_profiles_bands(corpus):
    assert sorted(corpus["embedder"].pages) == sorted(
        (name, number, BANDS) for name, number in NEGATED
    )
    assert BANDS == 8


def test_a_page_is_stored_with_its_number_and_each_bands_sign_bits(
    shared_vespa, corpus
):
    stored = _stored(shared_vespa, corpus["tenant"])

    assert sorted(
        (
            page["document_title"],
            page["page_number"],
            page["page_count"],
            page["document_type"],
            sorted(page["embedding_binary"].items()),
        )
        for page in stored
    ) == sorted(
        (
            f"{name}.pdf",
            number,
            len(DOCUMENTS[name]),
            "pdf",
            sorted(
                (str(band), _sign_bits(negated)) for band, negated in enumerate(bands)
            ),
        )
        for (name, number), bands in NEGATED.items()
        if name != "reef"
    )
    assert sorted(len(page["embedding_binary"]) for page in stored) == [
        2,
        8,
        8,
        8,
        8,
    ]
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


def test_a_page_ranks_by_its_best_band(client, corpus):
    """Atlas answers with page 1, whose sixth band alone is near the query.
    Its top band would put page 3 first and the mean of its bands page 2."""
    assert _search(client, corpus["tenant"]) == [("atlas.pdf", 1), ("ledger.pdf", 1)]


def test_the_8bit_query_ranks_by_its_weights_over_the_best_bands_bits(client, corpus):
    """The one dimension atlas page 1's near band negates carries the query's
    weight, so the 8-bit query prefers page 2."""
    assert _search(client, corpus["tenant"], strategy="float_binary") == [
        ("atlas.pdf", 2),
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
            [("atlas.pdf", 1), ("ledger.pdf", 1)],
            [("reef.pdf", 1)],
        ]
        * 4
    )


def test_a_page_the_embedder_refuses_fails_naming_it_and_keeps_the_rest(
    shared_vespa, pdfs
):
    tenant = f"docpagefail{uuid.uuid4().hex[:8]}:unit"
    with _embedder() as embedder:
        embedder.fail = {("atlas", 2)}
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, embedder.url)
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
    assert "page embedder overloaded" in failures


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
        _config_manager(shared_vespa, corpus["embedder"].url)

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
            "service": SERVICE,
            "failure": "InferenceServiceUnavailableError",
            "retry_after_s": QUERY_ENCODER_RETRY_AFTER_S,
            "message": (
                f"The query encoder for profile '{PROFILE}' is unavailable: "
                f"inference service '{SERVICE}' did not serve the request "
                "(InferenceServiceUnavailableError). "
                f"Retry after {QUERY_ENCODER_RETRY_AFTER_S}s."
            ),
        }
    }


def _agent(shared_vespa, tenant: str, endpoint: str) -> DocumentAgent:
    """The document agent on the page profile alone, built as the runtime
    builds it, the profile's service resolving to ``endpoint``."""
    store = InMemoryConfigStore()
    store.initialize()
    manager = ConfigManager(store=store)
    manager.set_system_config(SystemConfig(inference_service_urls={SERVICE: endpoint}))
    QueryEncoderFactory._encoder_cache.clear()
    return DocumentAgent(
        deps=DocumentAgentDeps(
            visual_profile=PROFILE,
            tenant_id=tenant,
            vespa_endpoint=f"http://localhost:{shared_vespa['http_port']}",
            encoder_config=get_config(SYSTEM_TENANT_ID, manager),
            deployed_document_schemas=(PROFILE,),
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
        )
    )


def _pages_found(results) -> list[tuple]:
    return [
        (
            result.title,
            result.page_number,
            result.page_count,
            result.strategy_used,
            result.relevance_score,
        )
        for result in results
    ]


def test_the_document_agent_answers_each_document_with_its_best_bands_page(
    shared_vespa, corpus
):
    agent = _agent(shared_vespa, corpus["tenant"], corpus["embedder"].url)
    other = _agent(shared_vespa, corpus["other"], corpus["embedder"].url)

    found = asyncio.run(agent.search_documents(QUERY, strategy="visual", limit=5))
    one = asyncio.run(agent.search_documents(QUERY, strategy="visual", limit=1))
    elsewhere = asyncio.run(other.search_documents(QUERY, strategy="visual", limit=5))

    assert _pages_found(found) == [
        ("atlas.pdf", 1, 3, "visual", _hamming_score(1)),
        ("ledger.pdf", 1, 2, "visual", _hamming_score(4)),
    ]
    assert _pages_found(one) == [("atlas.pdf", 1, 3, "visual", _hamming_score(1))]
    assert _pages_found(elsewhere) == [("reef.pdf", 1, 1, "visual", _hamming_score(0))]


def test_document_agent_searches_together_each_read_their_own_tenant(
    shared_vespa, corpus
):
    tenants = [corpus["tenant"], corpus["other"]] * 3
    agents = [
        _agent(shared_vespa, tenant, corpus["embedder"].url) for tenant in tenants
    ]

    async def search_all():
        return await asyncio.gather(
            *(
                agent.search_documents(QUERY, strategy="visual", limit=5)
                for agent in agents
            )
        )

    answers = asyncio.run(search_all())

    assert [_pages_found(answer) for answer in answers] == [
        [
            ("atlas.pdf", 1, 3, "visual", _hamming_score(1)),
            ("ledger.pdf", 1, 2, "visual", _hamming_score(4)),
        ],
        [("reef.pdf", 1, 1, "visual", _hamming_score(0))],
    ] * 3


def test_the_document_agent_fails_naming_a_down_embedder(shared_vespa, corpus):
    """Every search names the profile and the service that is down: the ones
    that dialed it, and the one its breaker, open by then, refused."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    agent = _agent(shared_vespa, corpus["tenant"], dead)
    failures = []
    try:
        for _ in range(6):
            with pytest.raises(EncoderUnavailableError) as failure:
                asyncio.run(agent.search_documents(QUERY, strategy="visual", limit=5))
            failures.append(failure.value)
    finally:
        QueryEncoderFactory._encoder_cache.clear()

    assert [
        (fault.profile, fault.service, type(fault.__cause__)) for fault in failures
    ] == [(PROFILE, SERVICE, InferenceServiceUnavailableError)] * 5 + [
        (PROFILE, SERVICE, CircuitOpenError)
    ]
    assert str(failures[0].__cause__).split(": ConnectionError: ")[0] == (
        f"{SERVICE} at {dead} did not answer"
    )


def _text_page(lines: dict[int, str]) -> Image.Image:
    """A letter-sized page that is blank but for one line of text at each
    given height."""
    page = Image.new("RGB", (816, 1056), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=22)
    for top, text in lines.items():
        draw.text((72, top), text, fill="black", font=font)
    return page


def _drawn_pdf(folder: Path, name: str, pages: list[Image.Image]) -> Path:
    path = folder / f"{name}.pdf"
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:])
    return path


@pytest.mark.requires_models
@pytest.mark.slow
def test_the_served_model_finds_a_page_by_one_line_of_it(
    shared_vespa, remote_inference, tmp_path
):
    """The cluster's ``pplx_page_embed`` embeds pages that are blank but for
    a line or two of text; a query about one line finds that line's page."""
    endpoint = remote_inference.resolve(SERVICE).base_url
    notices = _drawn_pdf(
        tmp_path,
        "notices",
        [
            _text_page({90: "The swimming pool closes for repairs on 14 March."}),
            _text_page({930: "Parking permits cost 45 euros per quarter."}),
            _text_page(
                {
                    90: "Lost property is kept at the front desk for 30 days.",
                    930: "The library opens at 9 am on Saturdays.",
                }
            ),
        ],
    )
    recipes = _drawn_pdf(
        tmp_path,
        "recipes",
        [_text_page({500: "Simmer the lentils for 25 minutes with two bay leaves."})],
    )
    tenant = f"docbandreal{uuid.uuid4().hex[:8]}:unit"
    with telemetry_without_export():
        pipeline = _pipeline(shared_vespa, tenant, endpoint)
        for pdf in (notices, recipes):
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
                        "when does the swimming pool close",
                        "how much is a parking permit",
                        "how long is lost property kept",
                        "library opening time on Saturday",
                        "how long to cook lentils",
                    )
                }
    finally:
        QueryEncoderFactory._encoder_cache.clear()

    assert {query: rows[0] for query, rows in found.items()} == {
        "when does the swimming pool close": ("notices.pdf", 1),
        "how much is a parking permit": ("notices.pdf", 2),
        "how long is lost property kept": ("notices.pdf", 3),
        "library opening time on Saturday": ("notices.pdf", 3),
        "how long to cook lentils": ("recipes.pdf", 1),
    }
    assert {query: len(rows) for query, rows in found.items()} == dict.fromkeys(
        found, 2
    )
    assert sorted(
        (page["document_title"], page["page_number"], len(page["embedding_binary"]))
        for page in _stored(shared_vespa, tenant)
    ) == [
        ("notices.pdf", 1, BANDS),
        ("notices.pdf", 2, BANDS),
        ("notices.pdf", 3, BANDS),
        ("recipes.pdf", 1, BANDS),
    ]
