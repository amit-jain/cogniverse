"""``LLMJudgeCore._call_llm`` raises ``JudgeCallError`` when the judge fails.

The failure names the endpoint and the model and chains the transport or
decode error, so no caller can read a failed call as the judge's verdict.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from cogniverse_evaluation.evaluators.llm_judge import JudgeCallError, LLMJudgeCore

pytestmark = pytest.mark.unit


class _JudgeServer:
    """Real HTTP endpoint that answers every POST with a fixed status/body."""

    def __init__(self, status: int, body: bytes):
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.mark.asyncio
async def test_refused_connection_raises_naming_the_endpoint():
    port = _closed_port()
    judge = LLMJudgeCore(model_name="judge-m", base_url=f"http://127.0.0.1:{port}")

    with pytest.raises(JudgeCallError) as info:
        await judge._call_llm("rate this")

    err = info.value
    assert err.endpoint == f"http://127.0.0.1:{port}/v1/chat/completions"
    assert err.model == "judge-m"
    assert isinstance(err.__cause__, httpx.ConnectError)
    assert str(err).startswith(
        f"LLM judge call to http://127.0.0.1:{port}/v1/chat/completions "
        "(model judge-m) failed: ConnectError: "
    )


@pytest.mark.asyncio
async def test_server_error_status_raises_with_the_status():
    with _JudgeServer(503, b'{"error": "overloaded"}') as server:
        judge = LLMJudgeCore(model_name="judge-m", base_url=f"{server.base_url}/v1")
        with pytest.raises(JudgeCallError) as info:
            await judge._call_llm("rate this", system_prompt="be strict")

    err = info.value
    assert err.endpoint == f"{server.base_url}/v1/chat/completions"
    assert isinstance(err.__cause__, httpx.HTTPStatusError)
    assert err.__cause__.response.status_code == 503
    assert str(err).startswith(
        f"LLM judge call to {server.base_url}/v1/chat/completions "
        "(model judge-m) failed: HTTPStatusError: Server error '503 "
    )


@pytest.mark.asyncio
async def test_reply_without_choices_raises_not_returns_text():
    with _JudgeServer(200, json.dumps({"choices": []}).encode()) as server:
        judge = LLMJudgeCore(model_name="judge-m", base_url=server.base_url)
        with pytest.raises(JudgeCallError) as info:
            await judge._call_llm("rate this")

    err = info.value
    assert isinstance(err.__cause__, IndexError)
    assert str(err) == (
        f"LLM judge call to {server.base_url}/v1/chat/completions "
        "(model judge-m) failed: IndexError: list index out of range"
    )


@pytest.mark.asyncio
async def test_non_json_reply_raises():
    with _JudgeServer(200, b"<html>gateway</html>") as server:
        judge = LLMJudgeCore(model_name="judge-m", base_url=server.base_url)
        with pytest.raises(JudgeCallError) as info:
            await judge._call_llm("rate this")

    assert isinstance(info.value.__cause__, json.JSONDecodeError)
    assert str(info.value).startswith(
        f"LLM judge call to {server.base_url}/v1/chat/completions "
        "(model judge-m) failed: JSONDecodeError: "
    )
