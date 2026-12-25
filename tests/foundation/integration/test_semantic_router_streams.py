"""A streamed completion through the live router stack reaches the caller
while the model is still writing it.

The stub model writes half an answer and goes on only once the test says it
has read that half, so a proxy that holds the reply back until it is whole
fails here whatever its speed."""

from __future__ import annotations

import json
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

pytestmark = pytest.mark.integration

TENANT = "stream-tenant"
TIER = "free"
# Below the stub's own hold limit: the first half has to arrive on its own.
FIRST_PIECE_BUDGET_S = 8


class _Stream:
    """One streamed completion, read a piece at a time."""

    def __init__(self, stack: dict, key: str, ending: str = "") -> None:
        self._stub = stack["stub_container"]
        self.key = key
        self.response = requests.post(
            f"{stack['base_url']}/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": f"HELD:{key}{ending}"}],
            },
            headers={"x-authz-user-id": TENANT, "x-authz-user-groups": TIER},
            stream=True,
            timeout=FIRST_PIECE_BUDGET_S,
        )
        self._events = (
            line.removeprefix("data: ")
            for line in self.response.iter_lines(chunk_size=1, decode_unicode=True)
            if line.startswith("data: ")
        )

    def piece(self) -> str:
        """The next text the model wrote."""
        for event in self._events:
            text = json.loads(event)["choices"][0]["delta"].get("content")
            if text:
                return text
        raise AssertionError("the stream ended without another piece")

    def release(self) -> None:
        subprocess.run(
            [
                "docker",
                "exec",
                self._stub,
                "sh",
                "-c",
                f"mkdir -p /tmp/stub-state && touch /tmp/stub-state/release-{self.key}",
            ],
            check=True,
            timeout=30,
        )

    def rest(self) -> list[str]:
        """What is left of the stream: each text, finish reason and marker."""
        left = []
        for event in self._events:
            if event == "[DONE]":
                left.append(event)
                continue
            (choice,) = json.loads(event)["choices"]
            left.append(choice["delta"].get("content") or choice["finish_reason"])
        return left


def _key() -> str:
    return uuid.uuid4().hex[:12]


def test_the_first_piece_arrives_before_the_model_writes_the_second(
    semantic_router_stack,
):
    stream = _Stream(semantic_router_stack, _key())
    first = stream.piece()
    stream.release()

    assert stream.response.status_code == 200
    assert first == f"{stream.key} first"
    assert stream.rest() == [" second", "stop", "[DONE]"]


def test_streams_held_together_each_get_their_own_pieces(semantic_router_stack):
    """Eight callers, each with its first piece before any model goes on."""
    count = 8
    all_read = threading.Barrier(count)

    def read(key: str) -> tuple[str, list[str]]:
        stream = _Stream(semantic_router_stack, key)
        first = stream.piece()
        all_read.wait(timeout=FIRST_PIECE_BUDGET_S)
        stream.release()
        return first, stream.rest()

    keys = [_key() for _ in range(count)]
    with ThreadPoolExecutor(count) as pool:
        got = list(pool.map(read, keys))

    assert got == [(f"{key} first", [" second", "stop", "[DONE]"]) for key in keys]


def test_a_model_that_stops_half_way_ends_the_stream_unfinished(semantic_router_stack):
    stream = _Stream(semantic_router_stack, _key(), ending=":cut")
    first = stream.piece()
    stream.release()

    assert first == f"{stream.key} first"
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        stream.rest()
