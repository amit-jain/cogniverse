"""The job executor embeds a post-action with the deployment's text embedder.

A Modal-hosted embedder answers 401 to a request with no bearer, which fails
every scheduled job with a post-action at delivery detection.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import numpy as np
import pytest

from cogniverse_core.common.models.semantic_embedder import (
    get_semantic_embedder,
    reset_semantic_embedder_cache,
)
from cogniverse_foundation.config.text_embedding import TextEmbedder
from cogniverse_runtime import job_executor as je

pytestmark = pytest.mark.unit

MODAL = "https://amit-jain--cogniverse-vllm-denseon-inference.modal.run"


@pytest.fixture(autouse=True)
def _fresh_embedders():
    reset_semantic_embedder_cache()
    yield
    reset_semantic_embedder_cache()


@pytest.fixture
def embed_server():
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(
                {
                    "path": self.path,
                    "body": body,
                    "authorization": self.headers.get("Authorization"),
                }
            )
            data = json.dumps(
                {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("model", "query", "document"),
    [
        (
            "google/embeddinggemma-2",
            "task: search result | query: save to wiki",
            "title: none | text: wiki knowledge base",
        ),
        ("lightonai/DenseOn", "query: save to wiki", "document: wiki knowledge base"),
    ],
)
def test_an_in_cluster_embedder_gets_its_models_prompts_and_no_credential(
    embed_server, monkeypatch, model, query, document
):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "real-bearer")
    url, requests = embed_server
    embedder = TextEmbedder(model=model, service="svc", url=url)

    vector = je._embed_text("save to wiki", embedder, is_query=True)
    je._embed_text("wiki knowledge base", embedder, is_query=False)

    np.testing.assert_allclose(vector, [0.6, 0.8], rtol=1e-6)
    assert requests == [
        {
            "path": "/v1/embeddings",
            "body": {"model": model, "input": [text]},
            "authorization": None,
        }
        for text in (query, document)
    ]


def test_a_modal_embedder_gets_the_environment_bearer(monkeypatch):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "real-bearer")
    client = get_semantic_embedder(model_name="lightonai/DenseOn", remote_url=MODAL)
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}
    client._session.post = MagicMock(return_value=response)

    je._embed_text(
        "save to wiki",
        TextEmbedder(model="lightonai/DenseOn", service="denseon", url=MODAL),
        is_query=True,
    )

    (call,) = client._session.post.call_args_list
    assert call.args == (f"{MODAL}/v1/embeddings",)
    assert call.kwargs["json"]["input"] == ["query: save to wiki"]
    assert dict(call.kwargs["headers"]) == {"Authorization": "Bearer real-bearer"}


def test_a_modal_embedder_without_a_bearer_fails_before_the_request(monkeypatch):
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

    with pytest.raises(
        RuntimeError,
        match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
    ):
        je._embed_text(
            "save to wiki",
            TextEmbedder(model="lightonai/DenseOn", service="denseon", url=MODAL),
            is_query=True,
        )
