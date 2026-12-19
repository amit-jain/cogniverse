"""The pplx page client: the exact requests it posts to ``pplx_page_embed``,
the band and query vectors it returns, and how it fails.

A test-owned HTTP server stands in for the service, records every request
body, and answers from a per-test script.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from cogniverse_core.common.models import model_loaders
from cogniverse_core.common.models.model_loaders import (
    PPLX_PAGE_BAND_COUNTS,
    PPLX_PAGE_LOADER,
    PPLX_PAGE_SERVICE,
    ModelLoaderFactory,
    get_or_load_model,
    served_int8,
)
from cogniverse_core.query.encoders import (
    PplxPageQueryEncoder,
    QueryEncoderFactory,
)
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.inference_specs import get_inference_service_spec

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

MODEL = "perplexity-ai/pplx-embed-v2-context-0.6b"
PAGE = b"\x89PNG\r\n\x1a\n one rendered page"
PROFILE = {
    "type": "document",
    "embedding_model": MODEL,
    "model_loader": "pplx_page",
    "model_config": {"bands": 8},
    "embedding_type": "multi_vector",
    "inference_services": {"embedding": "pplx_page_embed"},
    "schema_config": {"embedding_dim": 1024, "binary_dim": 128},
}


class _PageServer:
    """Answers ``POST /v1/embeddings`` with ``answer(body) -> (status, payload)``."""

    def __init__(self, answer) -> None:
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                with owner._lock:
                    owner.requests.append({"path": self.path, "body": body})
                status, payload = answer(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_PageServer":
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _vector(leading: list[float]) -> list[float]:
    return leading + [0] * (1024 - len(leading))


def _rows(vectors: list[list[float]]) -> tuple[int, dict]:
    return 200, {
        "data": [
            {"index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ]
    }


def _model(url: str, bands: int = 8):
    loader = ModelLoaderFactory.create_loader(
        MODEL,
        {
            "model_loader": "pplx_page",
            "model_config": {"bands": bands},
            "remote_inference_url": url,
        },
    )
    model, processor = loader.load_model()
    assert processor is None
    return model


def _page(tmp_path, name: str = "page_1.png", data: bytes = PAGE):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _dead_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.fixture
def clean_encoder_cache():
    """The encoder cache emptied around the test, and the models the test
    loaded closed and taken out of the model cache after it."""
    QueryEncoderFactory._encoder_cache.clear()
    before = set(model_loaders._model_cache)
    yield
    QueryEncoderFactory._encoder_cache.clear()
    for key in set(model_loaders._model_cache) - before:
        model, _ = model_loaders._model_cache.pop(key)
        model._close()


def test_the_names_are_the_services_own():
    spec = get_inference_service_spec(PPLX_PAGE_SERVICE)

    assert (PPLX_PAGE_SERVICE, PPLX_PAGE_LOADER) == ("pplx_page_embed", "pplx_page")
    assert PPLX_PAGE_BAND_COUNTS == (1, 2, 4, 8, 16, 32)
    assert (spec.model_id, spec.output_dimension) == (MODEL, 1024)


def test_a_page_is_posted_once_as_its_image_with_the_band_count(tmp_path):
    bands = [_vector([band + 1, -128, 127]) for band in range(8)]
    with _PageServer(lambda body: _rows(bands)) as server:
        vectors = _model(server.url).embed_image(_page(tmp_path))

    assert server.requests == [
        {
            "path": "/v1/embeddings",
            "body": {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(PAGE).decode("ascii")
                                },
                            }
                        ],
                    }
                ],
                "bands": 8,
            },
        }
    ]
    assert (vectors.dtype, vectors.shape) == (np.int8, (8, 1024))
    assert vectors[:, :4].tolist() == [[band + 1, -128, 127, 0] for band in range(8)]


def test_the_band_count_and_image_type_follow_the_profile_and_the_file(tmp_path):
    with _PageServer(lambda body: _rows([_vector([3])])) as server:
        vectors = _model(server.url, bands=1).embed_image(
            _page(tmp_path, "scan.jpg", b"jpeg bytes")
        )

    [request] = server.requests
    assert request["body"]["bands"] == 1
    assert request["body"]["messages"][0]["content"][0]["image_url"]["url"] == (
        "data:image/jpeg;base64," + base64.b64encode(b"jpeg bytes").decode("ascii")
    )
    assert vectors[:, :2].tolist() == [[3, 0]]


def test_a_page_too_small_for_every_band_keeps_the_bands_it_has(tmp_path):
    with _PageServer(lambda body: _rows([_vector([1]), _vector([2])])) as server:
        vectors = _model(server.url).embed_image(_page(tmp_path))

    assert vectors.shape == (2, 1024)
    assert vectors[:, 0].tolist() == [1, 2]


def test_a_query_is_posted_once_as_text_and_returned_as_one_row():
    with _PageServer(lambda body: _rows([_vector([-7, 9])])) as server:
        vector = _model(server.url).encode_query("where is the reef")

    assert server.requests == [
        {
            "path": "/v1/embeddings",
            "body": {"model": MODEL, "input": ["where is the reef"]},
        }
    ]
    assert (vector.dtype, vector.shape) == (np.int8, (1, 1024))
    assert vector[0, :3].tolist() == [-7, 9, 0]


@pytest.mark.parametrize(
    "answer, message",
    [
        (lambda body: _rows([]), "returned 0 band vectors for 8 bands"),
        (
            lambda body: _rows([_vector([1])] * 9),
            "returned 9 band vectors for 8 bands",
        ),
        (lambda body: (200, {"vectors": []}), "returned no band vectors for 8 bands"),
        (
            lambda body: (
                200,
                {
                    "data": [
                        {"index": 1, "embedding": _vector([1])},
                        {"index": 0, "embedding": _vector([2])},
                    ]
                },
            ),
            "returned band indices [1, 0]",
        ),
        (
            lambda body: _rows([[1] * 1023]),
            "returned vectors of shape (1, 1023); the service contract is 1024 "
            "dimensions",
        ),
        (
            lambda body: _rows([_vector([1]), [1, 2]]),
            "returned non-numeric vectors",
        ),
        (
            lambda body: _rows([_vector(["a"])]),
            "returned non-numeric vectors",
        ),
        (
            lambda body: _rows([_vector([0.5])]),
            "returned values outside the 8-bit form",
        ),
        (
            lambda body: _rows([_vector([128])]),
            "returned values outside the 8-bit form",
        ),
        (
            lambda body: _rows([_vector([-129])]),
            "returned values outside the 8-bit form",
        ),
    ],
)
def test_a_reply_that_is_not_the_band_vectors_raises(tmp_path, answer, message):
    with _PageServer(answer) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).embed_image(_page(tmp_path))

    assert str(caught.value) == f"pplx_page_embed at {server.url} {message}"
    assert len(server.requests) == 1


def test_a_query_reply_outside_the_8bit_form_raises():
    with _PageServer(lambda body: _rows([_vector([0.25])])) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).encode_query("x")

    assert str(caught.value) == (
        f"pplx_page_embed at {server.url} returned values outside the 8-bit form"
    )


def test_the_8bit_form_keeps_whole_values_in_range_and_refuses_the_rest():
    kept = served_int8(np.array([[-128.0, 0.0, 127.0]], dtype=np.float32), "here")

    assert (kept.dtype, kept.tolist()) == (np.int8, [[-128, 0, 127]])
    for value in (127.5, 128.0, -129.0, float("nan")):
        with pytest.raises(ValueError) as caught:
            served_int8(np.array([[value]], dtype=np.float32), "here")
        assert str(caught.value) == "here returned values outside the 8-bit form"


def test_a_refused_page_raises_once_with_the_server_body(tmp_path):
    refusal = {"detail": "unreadable image: cannot identify image file"}
    with _PageServer(lambda body: (400, refusal)) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).embed_image(_page(tmp_path))

    assert str(caught.value) == (
        f"pplx_page_embed at {server.url} rejected the request (400): "
        + json.dumps(refusal)
    )
    assert len(server.requests) == 1


def test_a_failing_service_is_attempted_once_and_raises_with_the_server_body(
    tmp_path,
):
    with _PageServer(lambda body: (503, {"detail": "model not loaded"})) as server:
        model = _model(server.url)
        with pytest.raises(InferenceServiceUnavailableError) as page:
            model.embed_image(_page(tmp_path))
        with pytest.raises(InferenceServiceUnavailableError) as query:
            model.encode_query("x")

    for caught in (page, query):
        assert caught.value.service == "pplx_page_embed"
        assert str(caught.value) == (
            f"pplx_page_embed at {server.url} failed (503): "
            '{"detail": "model not loaded"}'
        )
    assert len(server.requests) == 2


def test_a_down_service_raises_naming_the_service(tmp_path):
    url = _dead_url()
    model = _model(url)

    with pytest.raises(InferenceServiceUnavailableError) as page:
        model.embed_image(_page(tmp_path))
    with pytest.raises(InferenceServiceUnavailableError) as query:
        model.encode_query("x")

    for caught in (page, query):
        assert caught.value.service == "pplx_page_embed"
        assert str(caught.value).startswith(
            f"pplx_page_embed at {url} did not answer: ConnectionError: "
        )


def test_a_query_on_a_hung_service_times_out_after_one_attempt():
    def answer(body):
        time.sleep(3.0)
        return _rows([_vector([1])])

    with _PageServer(answer) as server:
        model = _model(server.url)
        model.client.query_encode_timeout_s = 0.5
        started = time.monotonic()
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            model.encode_query("x")
        elapsed = time.monotonic() - started

    assert caught.value.service == "pplx_page_embed"
    assert str(caught.value).startswith(
        f"pplx_page_embed at {server.url} did not answer: ReadTimeout: "
    )
    # One 0.5 s attempt; a retry would add at least another 0.5 s of backoff.
    assert elapsed < 1.0
    assert len(server.requests) == 1


def test_concurrent_pages_and_queries_each_get_their_own_vectors(tmp_path):
    def answer(body):
        if "input" in body:
            return _rows([_vector([int(body["input"][0].rsplit(" ", 1)[1])])])
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        page = int(base64.b64decode(url.split(",", 1)[1]).decode().rsplit(" ", 1)[1])
        return _rows([_vector([page, band]) for band in range(8)])

    with _PageServer(answer) as server:
        model = _model(server.url)
        barrier = threading.Barrier(16)
        pages: dict[int, list] = {}
        queries: dict[int, list] = {}

        def embed(index: int) -> None:
            path = _page(tmp_path, f"page_{index}.png", f"page {index}".encode())
            barrier.wait(30)
            pages[index] = model.embed_image(path)[:, :2].tolist()

        def encode(index: int) -> None:
            barrier.wait(30)
            queries[index] = model.encode_query(f"query {index}")[:, :1].tolist()

        threads = [threading.Thread(target=embed, args=(i,)) for i in range(8)] + [
            threading.Thread(target=encode, args=(i,)) for i in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert pages == {i: [[i, band] for band in range(8)] for i in range(8)}
    assert queries == {i: [[i]] for i in range(8)}
    assert len(server.requests) == 16


def test_the_loader_needs_an_endpoint_and_an_accepted_band_count():
    with pytest.raises(ValueError) as no_endpoint:
        ModelLoaderFactory.create_loader(
            MODEL, {"model_loader": "pplx_page", "model_config": {"bands": 8}}
        )
    refused = {}
    for bands in (None, 0, 3, 64, True, "8"):
        with pytest.raises(ValueError) as caught:
            ModelLoaderFactory.create_loader(
                MODEL,
                {
                    "model_loader": "pplx_page",
                    "model_config": {"bands": bands},
                    "remote_inference_url": "http://127.0.0.1:1",
                },
            )
        refused[repr(bands)] = str(caught.value)

    assert str(no_endpoint.value) == (
        "Unknown model_loader='pplx_page'. Valid loaders: "
        "['colbert', 'colpali', 'colqwen']"
    )
    assert refused == {
        repr(bands): "pplx_page model_config.bands must be one of "
        f"(1, 2, 4, 8, 16, 32), got {bands!r}"
        for bands in (None, 0, 3, 64, True, "8")
    }


def test_models_with_different_band_counts_are_cached_apart(clean_encoder_cache):
    url = _dead_url()

    def load(bands: int):
        return get_or_load_model(
            MODEL,
            {
                "model_name": MODEL,
                "model_loader": "pplx_page",
                "model_config": {"bands": bands},
                "remote_inference_url": url,
            },
            None,
        )[0]

    eight, one, eight_again = load(8), load(1), load(8)

    assert (eight.bands, one.bands) == (8, 1)
    assert eight is eight_again
    assert eight is not one


def test_the_profile_factory_builds_the_page_encoder(clean_encoder_cache):
    with _PageServer(lambda body: _rows([_vector([5, -5])])) as server:
        encoder = QueryEncoderFactory.create_for_profile(
            "document_pplx_page_mv",
            PROFILE,
            SystemConfig(
                backend_url="http://127.0.0.1",
                backend_port=9,
                inference_service_urls={"pplx_page_embed": server.url},
            ),
        )
        vector = encoder.encode("the quarterly revenue table")

    assert type(encoder) is PplxPageQueryEncoder
    assert encoder.multi_vector is True
    assert encoder.get_embedding_dim() == 1024
    assert [request["body"] for request in server.requests] == [
        {"model": MODEL, "input": ["the quarterly revenue table"]}
    ]
    assert (vector.dtype, vector.shape) == (np.int8, (1, 1024))
    assert vector[0, :3].tolist() == [5, -5, 0]


def test_the_encoder_refuses_a_profile_width_the_service_does_not_serve():
    with pytest.raises(ValueError) as caught:
        PplxPageQueryEncoder("http://127.0.0.1:1", MODEL, 768, 8)

    assert str(caught.value) == (
        "pplx_page_embed serves 1024-dim vectors but the profile indexes 768"
    )
