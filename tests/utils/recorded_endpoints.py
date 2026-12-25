"""Real service endpoints that replay one recorded answer.

Lets a test drive the production path -- the production client class, the same
adapter, the same HTTP round trip -- over a response body captured from a
served model. The client is the concrete type production builds; only the
answer is recorded, so what the test exercises is how cogniverse handles that
answer.
"""

from __future__ import annotations

import json
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig

# Characters of each chunk a recorded answer is streamed in.
STREAMED_CHUNK_CHARS = 8


def _handler(content, requests, hung_up):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 (http.server API)
            request = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            )
            requests.append(request)
            answer = content(request) if callable(content) else content
            if request.get("stream"):
                self._stream(request, answer)
                return
            if not isinstance(answer, str):
                answer = "".join(answer)
            body = json.dumps(
                {
                    "id": "chatcmpl-recorded",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "recorded",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, request, answer):
            if isinstance(answer, str):
                answer = [
                    answer[start : start + STREAMED_CHUNK_CHARS]
                    for start in range(0, len(answer), STREAMED_CHUNK_CHARS)
                ]
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for piece in answer:
                    self._chunk({"content": piece}, None)
                self._chunk({}, "stop")
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                hung_up.append(request)

        def _chunk(self, delta, finish_reason):
            chunk = {
                "id": "chatcmpl-recorded",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "recorded",
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        def log_message(self, *args):
            return

    return Handler


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# One recorded completion no signature's adapter can parse: a refusal, which
# is what a served model returns when it declines. A module given it takes its
# named ``schema_refused`` fallback.
RECORDED_REFUSAL = "I'm sorry, I cannot help with that request."


@contextmanager
def recorded_completion_lm(
    content, requests: list | None = None, hung_up: list | None = None
):
    """Yield the LM ``create_dspy_lm`` builds for a configured endpoint, the
    class every served call goes through. It answers every call with ``content``,
    or with ``content(request body)`` when it is callable. Each request body
    the endpoint received is appended to ``requests``.

    A streamed call gets the answer in chunks of ``STREAMED_CHUNK_CHARS``, or
    in the pieces of an answer that is an iterable of strings, each sent as
    the iterable yields it; the body of one whose caller hung up before the
    end is appended to ``hung_up``."""
    port = _free_port()
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        _handler(
            content,
            [] if requests is None else requests,
            [] if hung_up is None else hung_up,
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield create_dspy_lm(
            LLMEndpointConfig(
                model="openai/recorded",
                api_base=f"http://127.0.0.1:{port}/v1",
                api_key="not-required",
                num_retries=0,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _gliner_handler(
    entities: list[dict], answers: dict[str, list[dict]], on_request=None
):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 (http.server API)
            if on_request is not None:
                on_request()
            request = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            )
            body = json.dumps(
                {"entities": answers.get(request["text"], entities)}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    return Handler


@contextmanager
def recorded_gliner_extractor(entities: list[dict], *, model_name: str):
    """Yield the production ``GLiNERRelationshipExtractor`` over a recorded answer.

    The extractor and its remote client are the classes the served agent
    builds; the inference service answers every prediction with ``entities``,
    so a caller can steer the analysis path without a loaded model.
    """
    from cogniverse_agents.routing.relationship_extraction_tools import (
        GLiNERRelationshipExtractor,
    )
    from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _gliner_handler(entities, {}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    try:
        extractor = GLiNERRelationshipExtractor(
            model_name=model_name, inference_url=url
        )
        extractor.gliner_model = RemoteGlinerClient(
            url=url, model_name=model_name, timeout=10.0
        )
        yield extractor
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


GLICLASS_MODEL = "knowledgator/gliclass-v4-edge"
GLICLASS_REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"


def _gliclass_handler(
    answers_by_text, requests, unavailable_adapters, several, wants, on_request=None
):
    from cogniverse_core.common.router_vocabulary import (
        STEPS_CRITERIA,
        WANTS_CRITERIA,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 (http.server API)
            if on_request is not None:
                on_request()
            request = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            )
            requests.append(request)
            named = [q["adapter"] for q in request["questions"] if q["adapter"]]
            refused = [a for a in named if a["id"] in unavailable_adapters]
            if refused:
                status, body = (
                    424,
                    {
                        "error": "adapter_unavailable",
                        "adapter_id": refused[0]["id"],
                        "adapter_uri": refused[0]["uri"],
                        "reason": unavailable_adapters[refused[0]["id"]],
                    },
                )
            else:
                answers = []
                for question in request["questions"]:
                    labels = list(question["labels"])
                    if labels == list(STEPS_CRITERIA):
                        predictions = [
                            {
                                "one": 1.0 - several.get(text, 0.0),
                                "several": several.get(text, 0.0),
                            }
                            for text in request["queries"]
                        ]
                    elif labels == list(WANTS_CRITERIA):
                        predictions = [
                            {
                                "answer": wants.get(text, 0.0),
                                "items": 1.0 - wants.get(text, 0.0),
                            }
                            for text in request["queries"]
                        ]
                    else:
                        predictions = [
                            {label: answers_by_text[text][label] for label in labels}
                            for text in request["queries"]
                        ]
                    adapter = question["adapter"]
                    answers.append(
                        {
                            "predictions": predictions,
                            "adapter_id": adapter["id"] if adapter else None,
                        }
                    )
                status, body = (
                    200,
                    {
                        "answers": answers,
                        "model": GLICLASS_MODEL,
                        "model_revision": GLICLASS_REVISION,
                    },
                )
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    return Handler


@contextmanager
def recorded_gliclass_router(
    answers, *, unavailable_adapters=None, several=None, wants=None, on_request=None
):
    """Yield ``(client, requests)``: the production ``RemoteGliclassClient``
    over a router service answering every question of a request, and the
    list of request bodies the service received. A source question is
    answered per text with ``answers[text]`` (label probabilities, returned
    for the labels the question names, in its order); the one-search or
    several-steps question with ``several[text]`` as the probability of
    several steps, 0.0 for a text it does not name; the answer-or-items
    question with ``wants[text]`` as the probability of a question to answer,
    0.0 for a text it does not name. A request naming an
    adapter id in ``unavailable_adapters`` is answered with the service's
    424. ``on_request`` is called as each request arrives, before it is
    read."""
    from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

    requests: list = []
    port = _free_port()
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        _gliclass_handler(
            answers,
            requests,
            unavailable_adapters or {},
            several or {},
            wants or {},
            on_request,
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield RemoteGliclassClient(f"http://127.0.0.1:{port}", GLICLASS_MODEL), requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@contextmanager
def recorded_gliner_client(
    entities: list[dict],
    *,
    model_name: str,
    answers: dict[str, list[dict]] | None = None,
    on_request=None,
):
    """Yield the production ``RemoteGlinerClient`` over a GLiNER service that
    answers a prediction for a text in ``answers`` with that text's entities
    and every other prediction with ``entities``. ``on_request`` is called as
    each request arrives, before it is read."""
    from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

    port = _free_port()
    server = ThreadingHTTPServer(
        ("127.0.0.1", port), _gliner_handler(entities, answers or {}, on_request)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield RemoteGlinerClient(
            f"http://127.0.0.1:{port}", model_name=model_name, timeout=10.0
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
