"""The EmbeddingGemma 2 image profile, stored as sign bits alone.

The production pipeline loads generated images, embeds each through a
test-owned EmbeddingGemma 2 endpoint (OpenAI-compatible ``/v1/embeddings``)
and feeds the session's Vespa; the search route ranks them. Every image is one
colour, so the endpoint knows which image it was sent from the bytes alone.
"""

from __future__ import annotations

import asyncio
import base64
import io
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

import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from cogniverse_core.common.models.model_loaders import (
    OMNI_QUERY_PROMPT,
    RemoteEmbeddingGemma2Loader,
)
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.http_errors import (
    QUERY_ENCODER_RETRY_AFTER_S,
    QUERY_ENCODER_UNAVAILABLE,
)
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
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

PROFILE = "image_embeddinggemma2_sv"
REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
DIM = get_inference_service_spec("vllm_omni_embed").output_dimension

# name -> (colour, file type)
IMAGES = {
    "kite": ((255, 0, 0), "png"),
    "dunes": ((0, 255, 0), "png"),
    "lagoon": ((0, 0, 255), "jpg"),
    "cliff": ((255, 255, 0), "png"),
    "reef": ((255, 0, 255), "png"),
}
MIME = {"png": "image/png", "jpg": "image/jpeg"}
# The query is positive in every dimension, so an image's Hamming distance
# from it is the number of dimensions the image negates, and the float query
# over the stored bits costs it twice the query's weight in each of them.
QUERY = "a red kite over the dunes"
QUERY_WEIGHTS = {0: 5.0, 4: 0.1, 5: 0.1, 6: 0.1}
NEGATED = {
    "kite": [0],  # distance 1, costs 10
    "dunes": [1, 2],  # distance 2, costs 4
    "lagoon": [4, 5, 6],  # distance 3, costs 0.6
    "cliff": [1, 2, 3, 7],  # distance 4, costs 8
    "reef": [],  # the query itself, in another tenant
}


def _query_vector() -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    for dim, weight in QUERY_WEIGHTS.items():
        vector[dim] = weight
    return vector / np.linalg.norm(vector)


def _image_vector(name: str) -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    vector[NEGATED[name]] = -1.0
    return vector / np.linalg.norm(vector)


def _sign_bits(vector: np.ndarray) -> list[int]:
    return np.packbits(vector > 0).astype(np.int8).tolist()


def _make_image(folder: Path, name: str) -> Path:
    colour, kind = IMAGES[name]
    path = folder / f"{name}.{kind}"
    Image.new("RGB", (48, 32), colour).save(path, quality=95)
    return path


def _name_of(image_bytes: bytes) -> str:
    """Which image these bytes are: the one whose colour its centre is nearest."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        pixel = image.convert("RGB").getpixel((24, 16))
    return min(
        IMAGES,
        key=lambda name: sum((a - b) ** 2 for a, b in zip(IMAGES[name][0], pixel)),
    )


class _Omni:
    """An EmbeddingGemma 2 endpoint answering each image and the query with
    its own vector. ``fail`` names images answered 503; ``gate``, when set,
    holds every image request until that many are waiting."""

    def __init__(self) -> None:
        self.images: list[tuple[str, str, list[str], bool]] = []
        self.fail: set[str] = set()
        self.gate: threading.Barrier | None = None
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
        header, data = content[0]["image_url"]["url"].split(",", 1)
        sent = base64.b64decode(data)
        name = _name_of(sent)
        kind = IMAGES[name][1]
        with self._lock:
            self.images.append((name, header, types, sent == _file_bytes(name, kind)))
        if self.gate is not None:
            self.gate.wait()
        if name in self.fail:
            return 503, {"error": "omni embed overloaded"}
        return 200, {"data": [{"embedding": _image_vector(name).tolist()}]}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


_FILES: dict[str, bytes] = {}


def _file_bytes(name: str, kind: str) -> bytes:
    return _FILES[f"{name}.{kind}"]


@contextmanager
def _omni():
    endpoint = _Omni()
    try:
        yield endpoint
    finally:
        endpoint.close()


def _config_manager(shared_vespa, endpoint: str):
    return make_config_manager(
        shared_vespa, inference_service_urls={"vllm_omni_embed": endpoint}
    )


def _shipped() -> dict:
    return json.loads((REPO / "configs" / "config.json").read_text())


def _shipped_profile() -> dict:
    return _shipped()["backend"]["profiles"][PROFILE]


def _pipeline(shared_vespa, tenant: str, endpoint: str) -> VideoIngestionPipeline:
    """The production pipeline for the shipped profile, built as the
    ingestion worker builds it: no pipeline settings of its own, so they come
    from the shipped config, whose top-level settings write descriptions while
    the profile's own do not. Its embedding service resolves to ``endpoint``
    as the runtime resolves it."""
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
                "profiles": {PROFILE: _shipped_profile()},
            },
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
def images(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("binary_images")
    paths = {name: _make_image(folder, name) for name in IMAGES}
    _FILES.update({path.name: path.read_bytes() for path in paths.values()})
    return paths


@pytest.fixture(scope="module")
def corpus(shared_vespa, images):
    """Four images ingested for one tenant and a fifth for another."""
    tenant = f"binimage{uuid.uuid4().hex[:8]}:unit"
    other = f"binimgother{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, omni.url)
            for name in ("kite", "dunes", "lagoon", "cliff"):
                asyncio.run(pipeline.process_video_async_with_strategies(images[name]))
            other_pipeline = _pipeline(shared_vespa, other, omni.url)
            asyncio.run(
                other_pipeline.process_video_async_with_strategies(images["reef"])
            )
        _wait_for_count(shared_vespa, tenant, 4)
        _wait_for_count(shared_vespa, other, 1)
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


def _search(client, tenant: str, **extra) -> list[str]:
    """The image each result is, in rank order."""
    response = client.post(
        "/search/",
        json={"query": QUERY, "profile": PROFILE, "tenant_id": tenant, **extra},
    )
    assert response.status_code == 200, response.text
    return [row["document_id"] for row in response.json()["results"]]


def test_each_image_is_sent_once_as_its_stored_bytes(corpus):
    assert sorted(corpus["omni"].images) == sorted(
        (name, f"data:{MIME[kind]};base64", ["image_url"], True)
        for name, (_, kind) in IMAGES.items()
    )


def test_an_image_is_stored_as_its_sign_bits_alone(shared_vespa, corpus, images):
    stored = _stored(shared_vespa, corpus["tenant"])

    assert {
        doc_id: (
            fields["image_id"],
            fields["image_title"],
            fields["embedding_binary"],
        )
        for doc_id, fields in stored.items()
    } == {
        f"{name}_seg_0": (
            name,
            images[name].name,
            _sign_bits(_image_vector(name)),
        )
        for name in ("kite", "dunes", "lagoon", "cliff")
    }
    assert [len(fields["embedding_binary"]) for fields in stored.values()] == ([96] * 4)
    assert {name for fields in stored.values() for name in fields} == {
        "creation_timestamp",
        "embedding_binary",
        "image_id",
        "image_title",
        "source_url",
    }


def test_the_float_query_reranks_the_nearest_images(client, corpus):
    # Float query over the stored bits: lagoon loses 0.6, dunes 4, cliff 8;
    # kite is the nearest in bits and loses 10.
    by_float = ["lagoon_seg_0", "dunes_seg_0", "cliff_seg_0", "kite_seg_0"]

    assert _search(client, corpus["tenant"]) == by_float
    assert _search(client, corpus["tenant"], strategy="phased") == by_float
    assert _search(client, corpus["tenant"], strategy="float_binary") == by_float
    assert _search(client, corpus["tenant"], top_k=2) == by_float[:2]


def test_binary_ranking_alone_orders_by_hamming_distance(client, corpus):
    assert _search(client, corpus["tenant"], strategy="binary_binary") == [
        "kite_seg_0",
        "dunes_seg_0",
        "lagoon_seg_0",
        "cliff_seg_0",
    ]


def test_another_tenants_images_are_never_returned(client, corpus):
    # reef is the query vector itself.
    assert _search(client, corpus["other"]) == ["reef_seg_0"]
    assert "reef_seg_0" not in _search(client, corpus["tenant"])


def test_searches_in_flight_together_return_what_they_return_alone(client, corpus):
    requests_ = [
        {"strategy": strategy, "top_k": top_k}
        for strategy in ("default", "binary_binary", "float_binary", "phased")
        for top_k in (1, 4)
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
    tenant = f"binimgdown{uuid.uuid4().hex[:8]}:unit"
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


def _embed(generator, image: Path, name: str):
    return generator.generate_embeddings(
        {
            "video_id": name,
            "video_path": str(image),
            "keyframes": [{"frame_id": 0, "timestamp": 0.0, "path": str(image)}],
        },
        Path(tempfile.gettempdir()),
    )


def test_an_image_that_fails_is_named_and_a_second_run_stores_it(shared_vespa, images):
    tenant = f"binimgfail{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        generator = _generator(shared_vespa, tenant, omni.url)
        omni.fail = {"dunes"}
        kept = _embed(generator, images["kite"], "kite")
        failed = _embed(generator, images["dunes"], "dunes")
        attempts = [name for name, *_ in omni.images]
        after_failure = sorted(_stored(shared_vespa, tenant))
        omni.fail = set()
        retried = _embed(generator, images["dunes"], "dunes")

    assert (kept.documents_fed, kept.errors) == (1, [])
    assert [(error["segment_id"], error["error_type"]) for error in failed.errors] == [
        ("dunes_seg_0", "HTTPError")
    ]
    assert failed.errors[0]["error"].startswith(
        f"Frame embedding failed for {images['dunes']}: "
        f"vllm_omni_embed at {omni.url} "
        'failed (503): {"error": "omni embed overloaded"}'
    )
    # The failed image is asked for twice: a 503 is attempted again once.
    assert attempts == ["kite", "dunes", "dunes"]
    assert (failed.documents_fed, after_failure) == (0, ["kite_seg_0"])
    assert (retried.documents_fed, retried.errors) == (1, [])
    _wait_for_count(shared_vespa, tenant, 2)
    assert {
        doc_id: fields["embedding_binary"]
        for doc_id, fields in _stored(shared_vespa, tenant).items()
    } == {
        "kite_seg_0": _sign_bits(_image_vector("kite")),
        "dunes_seg_0": _sign_bits(_image_vector("dunes")),
    }


def test_four_images_embedded_at_once_each_keep_their_own_vector(shared_vespa, images):
    tenant = f"binimgsame{uuid.uuid4().hex[:8]}:unit"
    names = ["kite", "dunes", "lagoon", "cliff"]
    with _omni() as omni:
        generator = _generator(shared_vespa, tenant, omni.url)
        # Every image waits until all four are in flight.
        omni.gate = threading.Barrier(4, timeout=120)

        def run(name: str):
            result = _embed(generator, images[name], name)
            return result.documents_fed, result.errors

        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(run, names))

    assert outcomes == [(1, [])] * 4
    assert sorted(name for name, *_ in omni.images) == sorted(names)
    _wait_for_count(shared_vespa, tenant, 4)
    assert {
        doc_id: fields["embedding_binary"]
        for doc_id, fields in _stored(shared_vespa, tenant).items()
    } == {f"{name}_seg_0": _sign_bits(_image_vector(name)) for name in names}


def test_a_profile_without_the_image_modality_embeds_no_image(images):
    with _omni() as omni:
        video_only, _ = RemoteEmbeddingGemma2Loader(
            "google/embeddinggemma-2",
            {"remote_inference_url": omni.url, "modalities": ["video"]},
        ).load_model()
        with pytest.raises(ValueError) as refused:
            video_only.embed_image(images["kite"])
        asked = list(omni.images)

    assert str(refused.value) == (
        "embeddinggemma2 embeds an image only for a profile whose modalities "
        "include 'image', got ['video']"
    )
    assert asked == []
