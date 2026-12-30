"""DocumentAgent search must not block the event loop.

Regression (PERF): _search_visual / _search_text were ``async def`` but issued
a blocking ``requests.post`` directly on the loop, stalling every other
coroutine for the full Vespa round-trip; _search_hybrid then awaited them
sequentially despite a 'parallel' comment. These prove the HTTP call is
offloaded and the hybrid runs both concurrently.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cogniverse_agents.document_agent import (
    DocumentAgent,
    DocumentAgentDeps,
    DocumentResult,
    DocumentSearchInput,
)
from cogniverse_core.query.serving_pause import ServingPausedError
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
)
from tests.fixtures.shipped_config import shipped_profiles_config

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _FakeResp:
    """Vespa's answer to a document-grouped query that matched nothing."""

    status_code = 200

    def json(self):
        return {
            "root": {
                "id": "toplevel",
                "relevance": 1.0,
                "fields": {"totalCount": 0},
                "children": [
                    {
                        "id": "group:root:0",
                        "relevance": 1.0,
                        "continuation": {"this": ""},
                    }
                ],
            }
        }


def _bare_agent() -> DocumentAgent:
    """Construct without the heavy __init__; set only what _search_* read."""
    agent = DocumentAgent.__new__(DocumentAgent)
    agent._vespa_endpoint = "http://fake-vespa:8080"
    agent._tenant_id = "test:test"
    agent._encoder_config = shipped_profiles_config()
    agent._text_profile = "document_text_semantic"
    agent._visual_profile = "document_pplx_page_mv"
    agent.schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    # query_encoder / text_query_encoder are lazy properties; set the backing
    # attrs so the real (heavy) encoders are never constructed.
    agent._query_encoder = SimpleNamespace(encode=lambda q: np.zeros((2, 3)))
    agent._text_query_encoder = SimpleNamespace(encode=lambda q: np.zeros((2, 3)))
    return agent


@pytest.mark.asyncio
async def test_search_visual_offloads_blocking_post(monkeypatch):
    """The blocking post must run in a worker thread: a coroutine scheduled
    alongside it must get to run (and release it) while it is in-flight. If the
    post ran on the loop, the releaser could never run and this would deadlock.
    """
    release = threading.Event()

    def blocking_post(url, json=None, timeout=None):
        # Only completes once the concurrent coroutine sets the event — which
        # can only happen if this call is OFF the event loop.
        assert release.wait(timeout=5), "event loop was blocked by requests.post"
        return _FakeResp()

    # document_agent does a local ``import requests`` inside the method, so
    # patch the real module's post (what that import resolves to).
    monkeypatch.setattr("requests.post", blocking_post)

    agent = _bare_agent()

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    # Will hang (then TimeoutError) on the old blocking code.
    results, _ = await asyncio.wait_for(
        asyncio.gather(agent._search_visual("q", 5), releaser()), timeout=5
    )
    assert results == []


@pytest.mark.asyncio
async def test_search_hybrid_runs_both_concurrently(monkeypatch):
    order: list[str] = []

    async def fake_visual(query, limit):
        order.append("v_start")
        await asyncio.sleep(0.1)
        order.append("v_end")
        return []

    async def fake_text(query, limit):
        order.append("t_start")
        await asyncio.sleep(0.1)
        order.append("t_end")
        return []

    agent = _bare_agent()
    monkeypatch.setattr(agent, "_search_visual", fake_visual)
    monkeypatch.setattr(agent, "_search_text", fake_text)

    await agent._search_hybrid("q", 5)

    # Concurrent execution: each starts before the other finishes. Sequential
    # awaits (the old code) would give [v_start, v_end, t_start, t_end].
    assert order.index("v_start") < order.index("t_end")
    assert order.index("t_start") < order.index("v_end")


def _patch_vespa_seam(monkeypatch):
    monkeypatch.setattr(
        "cogniverse_agents.search.vespa_query.vespa_search_post",
        lambda endpoint, params, *, timeout_s, correlation_id: _FakeResp(),
    )


@pytest.mark.asyncio
async def test_search_visual_offloads_blocking_encode(monkeypatch):
    """The ColPali query encode is a blocking HTTP/model call and must run in a
    worker thread like the Vespa post below it — inline on the loop it stalls
    every other coroutine for the whole encode round-trip."""
    release = threading.Event()

    def blocking_encode(query):
        assert release.wait(timeout=5), "event loop was blocked by query encode"
        return np.zeros((2, 3))

    agent = _bare_agent()
    agent._query_encoder = SimpleNamespace(encode=blocking_encode)
    _patch_vespa_seam(monkeypatch)

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent._search_visual("q", 5), releaser()), timeout=5
    )
    assert results == []


@pytest.mark.asyncio
async def test_search_text_offloads_blocking_encode(monkeypatch):
    """Same contract for the ColBERT text-query encode in _search_text."""
    release = threading.Event()

    def blocking_encode(query):
        assert release.wait(timeout=5), "event loop was blocked by query encode"
        return np.zeros((2, 3))

    agent = _bare_agent()
    agent._text_query_encoder = SimpleNamespace(encode=blocking_encode)
    _patch_vespa_seam(monkeypatch)

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent._search_text("q", 5), releaser()), timeout=5
    )
    assert results == []


PAGES, TEXT = "document_pplx_page_mv", "document_text_semantic"


def _found(*ids: str) -> list[DocumentResult]:
    return [
        DocumentResult(document_id=i, document_url=f"url/{i}", title=i) for i in ids
    ]


def _hybrid_agent(monkeypatch, visual, text) -> DocumentAgent:
    """The agent with both document profiles deployed; its two searches answer
    ``visual(query)`` and ``text(query)``."""
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile=TEXT,
            visual_profile=PAGES,
            tenant_id="acme:prod",
            deployed_document_schemas=("document_text", PAGES),
            encoder_config=shipped_profiles_config(),
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        )
    )

    def answering(half):
        async def search(query, limit):
            await asyncio.sleep(0)
            answer = half(query)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        return search

    async def no_page_text(results):
        return None

    monkeypatch.setattr(agent, "_search_visual", answering(visual))
    monkeypatch.setattr(agent, "_search_text", answering(text))
    monkeypatch.setattr(agent, "_add_page_text", no_page_text)
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (
            InferenceServiceUnavailableError(
                "pplx_page_embed", "embedder did not answer"
            ),
            "encode_failed",
        ),
        (
            ServingPausedError(profile="p", service="s", run="r"),
            "paused_for_optimization",
        ),
        (RuntimeError("index refused"), "search_failed"),
    ],
)
@pytest.mark.parametrize("failed", [PAGES, TEXT])
async def test_one_failed_half_leaves_the_other_ones_documents(
    monkeypatch, failure, reason, failed
):
    halves = {PAGES: _found("p1", "p2"), TEXT: _found("t1", "t2")}
    expected = [
        r.document_id for name in halves if name != failed for r in halves[name]
    ]
    halves[failed] = failure
    agent = _hybrid_agent(monkeypatch, lambda q: halves[PAGES], lambda q: halves[TEXT])

    with collecting_degradations() as recorded:
        output = await agent._process_impl(
            DocumentSearchInput(query="q", strategy="hybrid", limit=5)
        )

    assert [(r.document_id, r.relevance_score) for r in output.results] == [
        (expected[0], 1 / 61),
        (expected[1], 1 / 62),
    ]
    assert output.count == 2
    assert output.degraded_profiles == [{"profile": failed, "reason": reason}]
    assert recorded == [Degradation(f"profile_{reason}", failed)]


@pytest.mark.asyncio
async def test_both_halves_failing_raises_the_page_searchs_failure(monkeypatch):
    pages_down = InferenceServiceUnavailableError(
        "pplx_page_embed", "page embedder did not answer"
    )
    agent = _hybrid_agent(
        monkeypatch, lambda q: pages_down, lambda q: RuntimeError("index refused")
    )

    with collecting_degradations() as recorded:
        with pytest.raises(InferenceServiceUnavailableError) as raised:
            await agent._process_impl(
                DocumentSearchInput(query="q", strategy="hybrid", limit=5)
            )

    assert raised.value is pages_down
    assert recorded == []


@pytest.mark.asyncio
async def test_a_failed_half_is_named_only_in_its_own_request(monkeypatch):
    """One agent serves many requests at once: a request whose page search
    failed names it, the ones beside it name nothing."""

    def visual(query):
        if int(query) % 2:
            return InferenceServiceUnavailableError(
                "pplx_page_embed", "page embedder did not answer"
            )
        return _found(f"page-{query}")

    agent = _hybrid_agent(monkeypatch, visual, lambda q: _found(f"text-{q}"))

    outputs = await asyncio.gather(
        *(
            agent._process_impl(
                DocumentSearchInput(query=str(n), strategy="hybrid", limit=5)
            )
            for n in range(20)
        )
    )

    assert [
        ([r.document_id for r in output.results], output.degraded_profiles)
        for output in outputs
    ] == [
        ([f"text-{n}"], [{"profile": PAGES, "reason": "encode_failed"}])
        if n % 2
        else ([f"text-{n}", f"page-{n}"], [])
        for n in range(20)
    ]
