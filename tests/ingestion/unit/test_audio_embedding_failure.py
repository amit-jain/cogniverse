"""Acoustic and semantic embeddings raise on failure; neither returns zeros.

A zero vector indexed in Vespa is searchable and meaningless; the ingestion
path's per-segment handler records the raised failure instead.
"""

from __future__ import annotations

import json
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import numpy as np
import pytest
import requests

from cogniverse_core.common.models.semantic_embedder import (
    configure_semantic_embedder_defaults,
    reset_semantic_embedder_cache,
)
from cogniverse_runtime.ingestion.exceptions import EmbeddingGenerationError
from cogniverse_runtime.ingestion.processors.audio_embedding_generator import (
    AudioEmbeddingGenerator,
)


def test_clap_failure_raises_instead_of_zero_vector():
    gen = object.__new__(AudioEmbeddingGenerator)
    # Pre-seed the lazy-loaded backing attrs so no real model loads; the
    # processor raises to simulate a CLAP/decode failure.
    gen._clap_model = object()
    gen._clap_processor = Mock(side_effect=RuntimeError("CLAP boom"))
    gen._clap_endpoint_url = None  # in-process path, no sidecar

    with pytest.raises(RuntimeError, match="CLAP boom"):
        gen.generate_acoustic_embedding(audio_array=np.zeros(48000, dtype=np.float32))


@contextmanager
def _embedding_service(status: int, body: dict):
    """An OpenAI-compatible ``/v1/embeddings`` server answering every POST
    with ``status`` and ``body``; yields its base URL and the inputs posted."""
    posted: list[list[str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            posted.append(json.loads(self.rfile.read(length))["input"])
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", posted
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def semantic_endpoint():
    """Point the semantic embedder factory at a test-owned URL for one test."""

    def _configure(url: str) -> None:
        reset_semantic_embedder_cache()
        configure_semantic_embedder_defaults(remote_url=url, model_name="denseon-test")

    yield _configure
    reset_semantic_embedder_cache()
    configure_semantic_embedder_defaults(remote_url=None, model_name=None)


def test_semantic_embedding_service_error_raises_instead_of_zero_vector(
    semantic_endpoint,
):
    with _embedding_service(503, {"error": "overloaded"}) as (url, posted):
        semantic_endpoint(url)
        gen = AudioEmbeddingGenerator(semantic_model="denseon-test")
        with pytest.raises(EmbeddingGenerationError) as raised:
            gen.generate_semantic_embedding("a dog barks twice")

    assert posted == [["document: a dog barks twice"]]
    assert str(raised.value) == (
        "Semantic embedding failed: HTTPError: 503 Server Error: Service "
        f"Unavailable for url: {url}/v1/embeddings (Context: "
        "model_name=denseon-test, segment_count=None, embedding_type=semantic)"
    )
    assert type(raised.value.__cause__) is requests.HTTPError
    assert raised.value.__cause__.response.status_code == 503


def test_semantic_embedding_service_down_raises_with_the_endpoint(semantic_endpoint):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{reserved.getsockname()[1]}"
    semantic_endpoint(dead)
    gen = AudioEmbeddingGenerator(semantic_model="denseon-test")

    with pytest.raises(EmbeddingGenerationError) as raised:
        gen.generate_semantic_embedding("a dog barks twice")

    assert str(raised.value).startswith(
        "Semantic embedding failed: ConnectionError: denseon-test request to "
        f"{dead}/v1/embeddings failed: "
    )
    assert type(raised.value.__cause__) is requests.ConnectionError


@pytest.mark.parametrize("text", ["", "   \n"])
def test_blank_text_raises_instead_of_zero_vector(text):
    gen = AudioEmbeddingGenerator(semantic_model="denseon-test")

    with pytest.raises(EmbeddingGenerationError) as raised:
        gen.generate_semantic_embedding(text)

    assert str(raised.value) == (
        "Semantic embedding needs non-empty text (Context: "
        "model_name=denseon-test, segment_count=None, embedding_type=semantic)"
    )
