"""The pplx-embed client: the exact request it posts to the vLLM pooling
server, the 8-bit vectors it returns, how it windows text, and how it fails.

A test-owned HTTP server stands in for ``pplx_embed``, records every request
body, and answers from a per-test script.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from cogniverse_core.common.models.model_loaders import (
    PPLX_BATCH,
    PPLX_WINDOW_CHARS,
    ModelLoaderFactory,
    char_windows,
    pplx_int8,
)
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

MODEL = "perplexity-ai/pplx-embed-v1-0.6b"


class _PplxServer:
    """Answers ``POST /v1/embeddings`` with ``answer(body) -> (status, payload)``."""

    def __init__(self, answer) -> None:
        self.bodies: list[dict] = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                with owner._lock:
                    owner.bodies.append({"path": self.path, **body})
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

    def __enter__(self) -> "_PplxServer":
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _vector(leading: list[float]) -> list[float]:
    return leading + [0.0] * (1024 - len(leading))


def _rows(vectors: list[list[float]]) -> tuple[int, dict]:
    return 200, {
        "data": [
            {"index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ]
    }


def _model(url: str):
    loader = ModelLoaderFactory.create_loader(
        MODEL, {"model_loader": "pplx_embed", "remote_inference_url": url}
    )
    model, _ = loader.load_model()
    return model


def test_the_8bit_form_is_the_models_own():
    values = np.array([0.0, 0.5, -0.5, 3.0, -3.0, 0.01, -0.004, 40.0])

    assert pplx_int8(values).tolist() == [0, 59, -59, 126, -126, 1, -1, 127]
    assert pplx_int8(values).dtype == np.int8


def test_a_document_batch_is_the_exact_request_and_returns_8bit_rows():
    def answer(body):
        return _rows([_vector([0.5, -3.0]), _vector([2.0])])

    with _PplxServer(answer) as server:
        vectors = _model(server.url).encode(["first text", "second text"])

    assert server.bodies == [
        {
            "path": "/v1/embeddings",
            "model": MODEL,
            "input": ["first text", "second text"],
        }
    ]
    assert vectors.dtype == np.int8
    assert vectors.shape == (2, 1024)
    assert vectors[:, :3].tolist() == [[59, -126, 0], [122, 0, 0]]


def test_a_query_carries_no_prompt():
    with _PplxServer(lambda body: _rows([_vector([1.0])])) as server:
        vector = _model(server.url).encode(["where is the glacier"], is_query=True)[0]

    assert [body["input"] for body in server.bodies] == [["where is the glacier"]]
    assert vector[:2].tolist() == [97, 0]


def test_texts_are_sent_sixteen_per_request_and_come_back_in_order():
    def answer(body):
        # Rows answered out of order; each text's index rides in its vector.
        rows = [
            {"index": index, "embedding": _vector([float(text.split()[1]) / 100])}
            for index, text in enumerate(body["input"])
        ]
        return 200, {"data": list(reversed(rows))}

    texts = [f"text {n}" for n in range(17)]
    with _PplxServer(answer) as server:
        vectors = _model(server.url).encode(texts)

    assert PPLX_BATCH == 16
    assert [body["input"] for body in server.bodies] == [texts[:16], texts[16:]]
    assert vectors[:, 0].tolist() == pplx_int8(np.arange(17) / 100).tolist()


def test_a_reply_with_the_wrong_width_raises():
    with _PplxServer(lambda body: _rows([[1.0] * 1023])) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).encode(["cat"])

    assert str(caught.value) == (
        f"pplx_embed at {server.url} returned vectors of shape (1, 1023); "
        "the service contract is 1024 dimensions"
    )


def test_a_reply_missing_a_row_raises():
    with _PplxServer(lambda body: _rows([_vector([1.0])])) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).encode(["cat", "dog"])

    assert (
        str(caught.value)
        == f"pplx_embed at {server.url} returned 1 vectors for 2 texts"
    )


def test_windows_tile_the_text_and_end_after_whitespace():
    words = "".join(f"lorem{n:04d} " for n in range(1300)).strip()

    assert PPLX_WINDOW_CHARS == 6000
    assert _model("http://127.0.0.1:1").text_windows([words, "short text"]) == [
        [(0, 6000), (6000, 12000), (12000, 12999)],
        [(0, 10)],
    ]


def test_a_window_with_no_whitespace_near_its_end_is_cut_at_its_size():
    text = "a" * 20 + " " + "b" * 45

    # The only space sits before the last fifth of the first window.
    assert char_windows(text, 30) == [(0, 30), (30, 60), (60, 66)]
    assert char_windows("abc def ghi", 8) == [(0, 8), (8, 11)]
    with pytest.raises(ValueError) as caught:
        char_windows("abc", 0)
    assert str(caught.value) == "window size must be positive, got 0"


def test_concurrent_encodes_land_on_their_own_text():
    def answer(body):
        index = int(body["input"][0].rsplit(" ", 1)[1])
        return _rows([_vector([0.0] * index + [1.0])])

    with _PplxServer(answer) as server:
        model = _model(server.url)
        barrier = threading.Barrier(8)
        results: dict[int, np.ndarray] = {}

        def embed(index: int) -> None:
            barrier.wait()
            results[index] = model.encode([f"item {index}"], is_query=True)[0]

        threads = [threading.Thread(target=embed, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert {index: int(np.argmax(vector)) for index, vector in results.items()} == {
        index: index for index in range(8)
    }
    assert len(server.bodies) == 8


def _dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_down_service_raises_naming_the_service():
    url = f"http://127.0.0.1:{_dead_port()}"

    with pytest.raises(InferenceServiceUnavailableError) as caught:
        _model(url).encode(["x"])

    assert caught.value.service == "pplx_embed"
    assert str(caught.value).startswith(f"pplx_embed at {url} did not answer: ")


def test_a_5xx_is_attempted_three_times_and_raises_with_the_server_body():
    with _PplxServer(lambda body: (503, {"error": "engine busy"})) as server:
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            _model(server.url).encode(["x"])

    assert caught.value.service == "pplx_embed"
    assert str(caught.value) == (
        f'pplx_embed at {server.url} failed (503): {{"error": "engine busy"}}'
    )
    assert len(server.bodies) == 3


def test_an_overlong_text_is_refused_once_with_the_server_body():
    refusal = {
        "error": {
            "message": "This model's maximum context length is 8192 tokens.",
            "type": "BadRequestError",
            "code": 400,
        }
    }
    with _PplxServer(lambda body: (400, refusal)) as server:
        with pytest.raises(ValueError) as caught:
            _model(server.url).encode(["x"])

    assert str(caught.value) == (
        f"pplx_embed at {server.url} rejected the request (400): " + json.dumps(refusal)
    )
    assert len(server.bodies) == 1


def test_a_query_on_a_failing_service_is_attempted_once():
    with _PplxServer(lambda body: (503, {"error": "engine busy"})) as server:
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            _model(server.url).encode(["x"], is_query=True)

    assert str(caught.value) == (
        f'pplx_embed at {server.url} failed (503): {{"error": "engine busy"}}'
    )
    assert len(server.bodies) == 1


def test_a_query_on_a_hung_service_times_out_after_one_attempt():
    def answer(body):
        time.sleep(3.0)
        return _rows([_vector([1.0])])

    with _PplxServer(answer) as server:
        model = _model(server.url)
        model.client.query_encode_timeout_s = 0.5
        started = time.monotonic()
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            model.encode(["x"], is_query=True)
        elapsed = time.monotonic() - started

    assert caught.value.service == "pplx_embed"
    # One 0.5 s attempt; a retry would add at least another 0.5 s of backoff.
    assert elapsed < 1.0
    assert len(server.bodies) == 1


def test_the_loader_needs_a_remote_endpoint():
    with pytest.raises(ValueError) as caught:
        ModelLoaderFactory.create_loader(MODEL, {"model_loader": "pplx_embed"})

    assert str(caught.value) == (
        "Unknown model_loader='pplx_embed'. Valid loaders: "
        "['colbert', 'colpali', 'colqwen']"
    )
