"""Minimal OpenAI-compatible stub backend for the local semantic-router stack.

Stands in for a real vLLM chat backend so the stack's assertions can be
exact and offline. It answers ``POST /v1/chat/completions`` and reflects
back, in the assistant message content (as JSON), everything the semantic
router decided and forwarded:

  - ``served_model``   — the ``model`` field the router sent (proves the
                         router rewrote ``auto``/the request into a concrete
                         catalog model)
  - ``reasoning``      — whether the router asked for reasoning, read from
                         ``chat_template_kwargs.enable_thinking`` /
                         ``.thinking`` / a top-level ``reasoning_effort``
  - ``routing_headers``— every ``x-*`` header that reached the backend:
                         the router's route key and what Envoy adds. The
                         router drops the caller-identity headers, so their
                         absence here is that drop
  - ``response_format``— the ``response_format`` object verbatim (proves a
                         ``json_schema`` payload survived the router's
                         request re-serialization)
  - ``echo``           — the last user message (proves the round trip)
  - ``temperature``    — the ``temperature`` the router forwarded
  - ``call_index``     — a per-process counter, incremented once per request
                         that reaches this backend. A router cache hit replays
                         a stored body verbatim, so a repeated ``call_index``
                         is a hit and a fresh one is an upstream call. Counting
                         calls is what separates "the cache answered" from "the
                         backend answered the same way twice".

When reasoning is requested it also fills ``message.reasoning_content`` and
``usage.completion_tokens_details.reasoning_tokens`` so a client can assert
the reasoning path was taken.

A user message beginning with ``FAULT:`` makes this backend fail in a named
way instead of answering, so the fault contract of everything in front of it
is exercised against one running stack:

  - ``FAULT:status:<code>`` — answer ``<code>`` with an OpenAI-shaped error
    body (the shape a real provider sends for 401/403/429/503)
  - ``FAULT:reset``         — close the connection with no response
  - ``FAULT:trickle:<s>``   — hold the request open ``<s>`` seconds, then answer

The sentinel travels in the request body, so it survives the router's request
re-serialization without depending on any header being forwarded.

A request with ``"stream": true`` whose last user message is ``HELD:<key>`` is
answered as server-sent events: the piece ``<key> first``, then nothing until
the file ``release-<key>`` appears under ``STUB_STATE_DIR``, then `` second``.
``HELD:<key>:cut`` closes the connection at that point instead.

Two files under ``STUB_STATE_DIR`` stand for the deployment state of a Modal
app, written from outside the container with ``docker exec``:

  - ``undeployed``   — every request gets what Modal's edge answers for an app
                       that is not deployed: 404, ``text/plain``,
                       ``modal-http: invalid function call``
  - ``cold_start_s`` — the next request waits that many seconds before it is
                       served, as the first request to a scaled-to-zero app
                       does; the file is consumed by that request

Pure standard library — the container needs only ``python:3.12-slim`` with
this file mounted; no pip install, nothing to break on first run.
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKEND_TAG = os.environ.get("BACKEND_TAG", "stub")
PORT = int(os.environ.get("PORT", "8000"))

# Every extension header that reaches the backend: the router's route key
# and whatever Envoy adds on the way.
_ROUTING_HEADER_PREFIXES = ("x-",)

_CALLS_LOCK = threading.Lock()
_CALLS = 0
_REQUESTS: list[dict] = []


_FAULT_PREFIX = "FAULT:"
_HELD_PREFIX = "HELD:"
# Longer than any caller here waits for the piece before the hold.
_HOLD_LIMIT_S = 15.0

STATE_DIR = os.environ.get("STUB_STATE_DIR", "/tmp/stub-state")
# Byte-for-byte what Modal's edge answers for an undeployed app.
UNDEPLOYED_BODY = b"modal-http: invalid function call\n"
_COLD_START_LOCK = threading.Lock()


def _undeployed() -> bool:
    return os.path.exists(os.path.join(STATE_DIR, "undeployed"))


def _take_cold_start() -> float:
    """Seconds the next request waits, consumed by the request that takes it."""
    path = os.path.join(STATE_DIR, "cold_start_s")
    with _COLD_START_LOCK:
        try:
            with open(path) as handle:
                seconds = float(handle.read())
        except FileNotFoundError:
            return 0.0
        os.remove(path)
    return seconds


# The error body shape a real OpenAI-compatible provider sends on a refusal:
# a single ``error`` object carrying message/type/code. The per-status values
# mirror what an upstream that rejects the key, the tenant or the rate sends.
_REFUSALS = {
    400: ("Malformed completion", "invalid_request_error", "invalid_request"),
    422: ("Invalid completion fields", "invalid_request_error", "invalid_fields"),
    502: ("Bad gateway", "server_error", "bad_gateway"),
    504: ("Gateway timeout", "server_error", "gateway_timeout"),
    401: ("Incorrect API key provided", "invalid_request_error", "invalid_api_key"),
    403: (
        "You are not allowed to access this model",
        "invalid_request_error",
        "model_not_permitted",
    ),
    429: (
        "Rate limit reached for this model",
        "rate_limit_error",
        "rate_limit_exceeded",
    ),
    503: ("The engine is currently overloaded", "server_error", "engine_overloaded"),
}


def refusal_body(status: int) -> dict:
    """The OpenAI-shaped error body this backend answers ``status`` with."""
    message, kind, code = _REFUSALS[status]
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def parse_fault(text: str) -> tuple[str, str] | None:
    """``(kind, argument)`` for a ``FAULT:`` sentinel message, else ``None``."""
    if not text.startswith(_FAULT_PREFIX):
        return None
    parts = text[len(_FAULT_PREFIX) :].split(":", 1)
    return (parts[0], parts[1] if len(parts) > 1 else "")


def _next_call_index() -> int:
    global _CALLS
    with _CALLS_LOCK:
        _CALLS += 1
        return _CALLS


def _reasoning_requested(body: dict) -> bool:
    ctk = body.get("chat_template_kwargs") or {}
    if ctk.get("enable_thinking") is True or ctk.get("thinking") is True:
        return True
    effort = body.get("reasoning_effort")
    return isinstance(effort, str) and effort.lower() in {"low", "medium", "high"}


def _last_user_message(body: dict) -> str:
    for msg in reversed(body.get("messages") or []):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
    return ""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_undeployed(self) -> None:
        self.send_response(404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(UNDEPLOYED_BODY)))
        self.end_headers()
        self.wfile.write(UNDEPLOYED_BODY)

    def do_GET(self):  # noqa: N802 (http.server API)
        if self.path.rstrip("/") == "/requests":
            with _CALLS_LOCK:
                records = list(_REQUESTS)
            self._send_json(200, {"requests": records})
        elif _undeployed():
            self._send_undeployed()
        elif self.path.rstrip("/") in ("/health", "/healthz", ""):
            self._send_json(200, {"status": "ok", "backend_tag": BACKEND_TAG})
        elif self.path.rstrip("/").endswith("/models"):
            self._send_json(
                200,
                {"object": "list", "data": [{"id": BACKEND_TAG, "object": "model"}]},
            )
        else:
            self._send_json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):  # noqa: N802 (http.server API)
        if not self.path.endswith("/chat/completions"):
            self._send_json(404, {"error": {"message": f"no route {self.path}"}})
            return

        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": {"message": "invalid JSON body"}})
            return

        prompt = _last_user_message(body)
        with _CALLS_LOCK:
            _REQUESTS.append({"prompt": prompt, "model": body.get("model")})
        if _undeployed():
            _next_call_index()
            self._send_undeployed()
            return
        cold_start_s = _take_cold_start()
        if cold_start_s:
            time.sleep(cold_start_s)
        fault = parse_fault(prompt)
        if BACKEND_TAG == "teacher" and prompt.startswith("TEACHER_FAULT:"):
            fault = parse_fault(prompt.removeprefix("TEACHER_").split("|", 1)[0])
        if fault is not None:
            # Counted like any other request that reached this backend, so a
            # caller can measure how many attempts a failure consumed.
            _next_call_index()
            self._serve_fault(*fault)
            return

        if body.get("stream") and prompt.startswith(_HELD_PREFIX):
            _next_call_index()
            self._stream_held(body, *prompt.removeprefix(_HELD_PREFIX).split(":", 1))
            return

        routing_headers = {
            k.lower(): v
            for k, v in self.headers.items()
            if k.lower().startswith(_ROUTING_HEADER_PREFIXES)
        }
        reasoning = _reasoning_requested(body)

        reflection = {
            "backend_tag": BACKEND_TAG,
            "served_model": body.get("model"),
            "reasoning": reasoning,
            "routing_headers": routing_headers,
            "response_format": body.get("response_format"),
            "echo": _last_user_message(body),
            "temperature": body.get("temperature"),
            "call_index": _next_call_index(),
        }
        message = {"role": "assistant", "content": json.dumps(reflection)}
        if reasoning:
            message["reasoning_content"] = f"[{BACKEND_TAG}] thinking about the request"

        usage = {"prompt_tokens": 8, "completion_tokens": 12, "total_tokens": 20}
        if reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": 7}

        self._send_json(
            200,
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model") or BACKEND_TAG,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    def _stream_held(self, body: dict, key: str, ending: str = "") -> None:
        """Stream half an answer, and the rest once the caller released it."""

        def send(data: str) -> None:
            event = f"data: {data}\n\n".encode()
            self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
            self.wfile.flush()

        def piece(delta: dict, finish_reason: str | None) -> str:
            return json.dumps(
                {
                    "id": "chatcmpl-stub-held",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": body.get("model") or BACKEND_TAG,
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish_reason}
                    ],
                }
            )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        send(piece({"role": "assistant", "content": f"{key} first"}, None))
        deadline = time.monotonic() + _HOLD_LIMIT_S
        while not os.path.exists(os.path.join(STATE_DIR, f"release-{key}")):
            if time.monotonic() > deadline:
                break
            time.sleep(0.02)
        if ending == "cut":
            self.close_connection = True
            self.connection.close()
            return
        send(piece({"content": " second"}, None))
        send(piece({}, "stop"))
        send("[DONE]")
        self.wfile.write(b"0\r\n\r\n")

    def _serve_fault(self, kind: str, argument: str) -> None:
        """Fail the request in the named way instead of answering it."""
        if kind == "misleading":
            status = int(argument)
            self._send_json(
                status,
                {
                    "error": {
                        "message": "503 timeout no healthy upstream connection refused",
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                    }
                },
            )
            return
        if kind == "status":
            status = int(argument)
            self._send_json(status, refusal_body(status))
            return
        if kind == "reset":
            self.close_connection = True
            self.wfile.close()
            return
        if kind == "trickle":
            time.sleep(float(argument))
            self._send_json(
                200,
                {
                    "id": "chatcmpl-stub-trickle",
                    "object": "chat.completion",
                    "created": 0,
                    "model": BACKEND_TAG,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "late"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )
            return
        self._send_json(400, {"error": {"message": f"unknown fault {kind!r}"}})

    def log_message(self, *args):  # silence per-request logging noise
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), _Handler)
    print(f"stub-upstream[{BACKEND_TAG}] listening on :{PORT}", flush=True)
    server.serve_forever()
