"""A stand-in for the ``vllm_omni_embed`` service: it answers each query text
with the vector a test gives it, over the service's own wire format."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from cogniverse_core.common.models.model_loaders import (
    OMNI_EMBED_SERVICE,
    OMNI_QUERY_PROMPT,
)
from cogniverse_foundation.inference_specs import get_inference_service_spec

DIMENSIONS = get_inference_service_spec(OMNI_EMBED_SERVICE).output_dimension


def unit_vector(negated: slice | list[int]) -> np.ndarray:
    """A unit vector of equal magnitudes, negative on ``negated``. Two of them
    are as far apart, by sign bits, as the dimensions one negates alone."""
    vector = np.ones(DIMENSIONS, dtype=np.float32)
    vector[negated] = -1.0
    return vector / np.linalg.norm(vector)


def sign_bits(vector: np.ndarray) -> list[int]:
    """``vector`` as an ``embedding_binary`` cell stores it."""
    return np.packbits(np.asarray(vector) > 0).astype(np.int8).tolist()


@contextmanager
def serve_omni(vectors: Callable[[str], np.ndarray | None]) -> Iterator[str]:
    """Serve ``vectors(query)`` for each query text at the yielded base URL. A
    text that lacks the query prompt, or that has no vector, is refused."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            [part] = body["messages"][0]["content"]
            text = part.get("text", "")
            query = text.removeprefix(OMNI_QUERY_PROMPT)
            vector = None if query == text else vectors(query)
            status, answer = (
                (400, {"error": f"unexpected query {text!r}"})
                if vector is None
                else (200, {"data": [{"embedding": np.asarray(vector).tolist()}]})
            )
            raw = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
