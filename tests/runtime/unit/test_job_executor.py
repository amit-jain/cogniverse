"""Coverage for the job_executor delivery-routing logic.

Drives the post-action router (``_execute_action``) against a real ASGI app
via ``httpx.ASGITransport`` and exercises the pure-helper classifiers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

import cogniverse_runtime.job_executor as je
from cogniverse_foundation.config.text_embedding import TextEmbedder
from cogniverse_runtime.job_executor import (
    _cosine_sim,
    _detect_deliveries,
    _execute_action,
    _is_pure_delivery,
)
from cogniverse_vespa.backend import SCHEMA_CONVERGENCE_TIMEOUT_S
from cogniverse_vespa.vespa_schema_manager import DEPLOY_REQUEST_TIMEOUT_S


@pytest.fixture(autouse=True)
def _clear_delivery_cache():
    je._delivery_embeddings.clear()
    yield
    je._delivery_embeddings.clear()


# ---- _cosine_sim ---------------------------------------------------------


def test_cosine_sim_identical_is_one():
    assert _cosine_sim([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_cosine_sim_orthogonal_is_zero():
    assert _cosine_sim([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_cosine_sim_zero_vector_guarded():
    assert _cosine_sim([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_sim_length_mismatch_raises():
    """zip() used to silently truncate the longer vector, producing a
    plausible-but-wrong similarity; mismatched dims must raise instead."""
    with pytest.raises(
        ValueError,
        match=r"cosine similarity requires equal-length vectors: got 2 and 3",
    ):
        _cosine_sim([1.0, 0.0], [1.0, 0.0, 0.0])


# ---- _is_pure_delivery ---------------------------------------------------


@pytest.mark.parametrize(
    "action,expected",
    [
        ("save to wiki", True),
        ("send to telegram", True),
        ("summarize and save to wiki", False),
        ("create a detailed report", False),
        # Documented example: "summary" is a processing intent, not pure
        # delivery — the raw result must be summarized first.
        ("send me a summary on telegram", False),
        ("post the analysis to wiki", False),
        ("Summarize, then save to wiki.", False),
        ("save to wiki, please.", True),
    ],
)
def test_is_pure_delivery(action, expected):
    assert _is_pure_delivery(action) is expected


# ---- _detect_deliveries (semantic match over stubbed embeddings) ---------


GEMMA = TextEmbedder(
    model="google/embeddinggemma-2", service="vllm_omni_embed", url="http://omni"
)
DENSEON = TextEmbedder(
    model="lightonai/DenseOn", service="denseon", url="http://denseon"
)


def _fake_embed(text: str, _embedder: TextEmbedder, *, is_query: bool = False) -> list:
    t = text.lower()
    has_wiki = "wiki" in t
    has_tg = "telegram" in t
    if has_wiki and has_tg:
        return [0.7, 0.7]
    if has_wiki:
        return [1.0, 0.0]
    if has_tg:
        return [0.0, 1.0]
    return [0.0, 0.0]


@pytest.mark.parametrize(
    "action,expected",
    [
        ("save this to the wiki", ["wiki"]),
        ("send it on telegram", ["telegram"]),
        ("save to wiki and send on telegram", ["wiki", "telegram"]),
        ("just think about it", []),
    ],
)
def test_detect_deliveries(monkeypatch, action, expected):
    monkeypatch.setattr(je, "_delivery_embeddings", {})
    monkeypatch.setattr(je, "_embed_text", _fake_embed)
    matched = _detect_deliveries(action, DENSEON)
    assert sorted(matched) == sorted(expected)


@pytest.mark.parametrize(
    ("embedder", "similarity", "expected"),
    [
        (GEMMA, 0.72, ["wiki"]),
        # What EmbeddingGemma 2 gives an action that names no destination.
        (GEMMA, 0.68, []),
        (DENSEON, 0.32, ["wiki"]),
        (DENSEON, 0.28, []),
    ],
)
def test_an_action_is_matched_on_its_models_own_scale(
    monkeypatch, embedder, similarity, expected
):
    monkeypatch.setattr(
        je, "_delivery_embeddings", {"wiki": [1.0, 0.0], "telegram": [0.0, -1.0]}
    )
    monkeypatch.setattr(
        je,
        "_embed_text",
        lambda text, used, *, is_query: [similarity, (1 - similarity**2) ** 0.5],
    )

    assert _detect_deliveries("an action", embedder) == expected


def test_a_model_without_a_measured_threshold_raises(monkeypatch):
    unmeasured = TextEmbedder(model="acme/embed", service="acme", url="http://acme")
    monkeypatch.setattr(je, "_embed_text", _fake_embed)

    with pytest.raises(RuntimeError) as failure:
        _detect_deliveries("save to wiki", unmeasured)

    assert str(failure.value) == (
        "Job delivery routing has no similarity threshold measured for acme/embed. "
        "Measured: ['google/embeddinggemma-2', 'lightonai/DenseOn']"
    )


# ---- _execute_action against a real ASGI app -----------------------------


BUILT_IN = {"summary": "summarizer_agent", "detailed_report": "detailed_report_agent"}


def _name_routes(app: FastAPI, asked: list, named=None) -> None:
    """``app`` answers ``GET /agents/route`` as the runtime does, with the
    agent ``named(tenant_id, form, source)`` gives (``BUILT_IN`` when None),
    and appends each request's query to ``asked``."""

    @app.get("/agents/route")
    async def _route(request: Request):
        asked.append(dict(request.query_params))
        query = request.query_params
        form, source = query["form"], query.get("source")
        agent = (
            BUILT_IN[form] if named is None else named(query["tenant_id"], form, source)
        )
        return {"form": form, "source": source, "agent": agent}


def _stub_app(named=None):
    app = FastAPI()
    calls = {"agent": [], "wiki": [], "telegram": [], "route": []}
    _name_routes(app, calls["route"], named)

    @app.post("/agents/{agent_name}/process")
    async def _process(agent_name: str, body: dict):
        assert body["agent_name"] == agent_name
        calls["agent"].append(body)
        return {
            "message": f"Generated summary for '{body['query']}'",
            "answer": f"PROCESSED:{body['query']}",
        }

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        calls["wiki"].append(body)
        return {"slug": "slug-1"}

    @app.post("/admin/messaging/send")
    async def _msg(body: dict):
        calls["telegram"].append(body)
        return {"status": "sent"}

    return app, calls


async def _step_of_action(action, query, previous, deliveries, monkeypatch, named=None):
    """The step ``action`` makes of ``previous``, and what it called."""
    monkeypatch.setattr(je, "_detect_deliveries", lambda *a, **kw: deliveries)
    app, calls = _stub_app(named)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        step = await _execute_action(
            client, "http://test", "acme:acme", action, query, previous, GEMMA
        )
    return step, calls


async def _run_action(action, query, context, deliveries, monkeypatch):
    step, calls = await _step_of_action(
        action, query, je.Step(context), deliveries, monkeypatch
    )
    return step.text, calls


async def test_pure_delivery_skips_agent_and_delivers_context(monkeypatch):
    result, calls = await _run_action(
        "save to wiki", "weekly news", "PRIOR RESULT", ["wiki"], monkeypatch
    )

    assert result == "PRIOR RESULT"
    assert calls["agent"] == [], "pure delivery must not call the agent"
    assert len(calls["wiki"]) == 1
    assert calls["wiki"][0]["response"]["answer"] == "PRIOR RESULT"
    assert calls["telegram"] == []


def _previous(title: str, text: str) -> dict:
    """The previous step's text as an answer agent is handed it."""
    return {"title": title, "content_type": "text", "description": text, "score": 1.0}


@pytest.mark.parametrize(
    "action,form",
    [
        ("summarize and save to wiki", "summary"),
        ("summarize and send on telegram", "summary"),
        ("send me a summary on Telegram", "summary"),
        ("explain it and message me", "summary"),
        ("write a short poem about it", "summary"),
        ("translate it into French", "summary"),
        ("create a detailed report", "detailed_report"),
        ("analyze the findings and save to wiki", "detailed_report"),
        ("write an analysis for the wiki", "detailed_report"),
        ("find related documents", None),
        ("search for newer papers and report them", None),
        ("research the authors", None),
        ("Summarize, then save to wiki.", "summary"),
        ("Report: this week's findings", "detailed_report"),
        ("Find related documents, please", None),
    ],
)
def test_the_form_an_action_asks_for(action, form):
    assert je._form_for_action(action) == form


@pytest.mark.parametrize(
    "reply,source",
    [
        ({"gateway": {"modality": "document"}}, "document"),
        ({"gateway": {"modality": "wiki"}, "modality": "video"}, "wiki"),
        ({"gateway": {"modality": "both"}}, None),
        ({"status": "blocked", "message": "Request blocked by pii"}, None),
        ({"gateway": "document"}, None),
        ({"modality": "document"}, None),
    ],
)
def test_the_source_a_gateway_reply_was_routed_to(reply, source):
    assert je._routed_source(reply) == source


async def test_an_answer_action_goes_to_the_agent_named_for_the_previous_source(
    monkeypatch,
):
    def named(tenant_id, form, source):
        return f"{source}_{form}_agent"

    summarized, summary_calls = await _step_of_action(
        "summarize and send on telegram",
        "weekly news",
        je.Step("PRIOR", "document"),
        ["telegram"],
        monkeypatch,
        named,
    )
    reported, report_calls = await _step_of_action(
        "create a detailed report",
        "weekly news",
        je.Step("PRIOR", "wiki"),
        [],
        monkeypatch,
        named,
    )

    assert summary_calls["route"] == [
        {"tenant_id": "acme:acme", "form": "summary", "source": "document"}
    ]
    assert report_calls["route"] == [
        {"tenant_id": "acme:acme", "form": "detailed_report", "source": "wiki"}
    ]
    assert [call["agent_name"] for call in summary_calls["agent"]] == [
        "document_summary_agent"
    ]
    assert [call["agent_name"] for call in report_calls["agent"]] == [
        "wiki_detailed_report_agent"
    ]
    assert summarized == je.Step("PROCESSED:summarize and send on telegram", "document")
    assert reported == je.Step("PROCESSED:create a detailed report", "wiki")
    assert [sent["message"] for sent in summary_calls["telegram"]] == [summarized.text]


async def test_an_answer_action_on_a_step_of_no_one_source_names_no_source(
    monkeypatch,
):
    step, calls = await _step_of_action(
        "summarize it", "weekly news", je.Step("PRIOR"), [], monkeypatch
    )

    assert calls["route"] == [{"tenant_id": "acme:acme", "form": "summary"}]
    assert [call["agent_name"] for call in calls["agent"]] == ["summarizer_agent"]
    assert step == je.Step("PROCESSED:summarize it", None)


async def test_a_delivery_and_a_search_ask_for_no_route(monkeypatch):
    saved, save_calls = await _step_of_action(
        "save to wiki", "weekly news", je.Step("PRIOR", "audio"), ["wiki"], monkeypatch
    )
    found, find_calls = await _step_of_action(
        "find related documents",
        "weekly news",
        je.Step("PRIOR", "audio"),
        [],
        monkeypatch,
    )

    assert (save_calls["route"], find_calls["route"]) == ([], [])
    assert saved == je.Step("PRIOR", "audio")
    # The stub's gateway reply names no routed source.
    assert found == je.Step(
        "PROCESSED:find related documents\n\nContext from the previous step:\nPRIOR",
        None,
    )


async def test_a_summarizing_action_delivers_the_summary_of_the_previous_text(
    monkeypatch,
):
    result, calls = await _run_action(
        "summarize and send on telegram",
        "weekly news",
        "PRIOR",
        ["telegram"],
        monkeypatch,
    )

    # tenant_id must travel INSIDE context — the /process route reads
    # task.context["tenant_id"] and the dispatcher 400s on a missing one; a
    # top-level tenant_id is silently dropped by AgentTask.
    assert calls["agent"] == [
        {
            "agent_name": "summarizer_agent",
            "query": "summarize and send on telegram",
            "context": {
                "tenant_id": "acme:acme",
                "search_results": [_previous("weekly news", "PRIOR")],
            },
        }
    ]
    assert result == "PROCESSED:summarize and send on telegram"
    assert [sent["message"] for sent in calls["telegram"]] == [result]
    assert calls["wiki"] == []


async def test_a_report_action_is_written_from_the_previous_text(monkeypatch):
    result, calls = await _run_action(
        "create a detailed report", "weekly news", "PRIOR", [], monkeypatch
    )

    assert calls["agent"] == [
        {
            "agent_name": "detailed_report_agent",
            "query": "create a detailed report",
            "context": {
                "tenant_id": "acme:acme",
                "search_results": [_previous("weekly news", "PRIOR")],
            },
        }
    ]
    assert result == "PROCESSED:create a detailed report"
    assert calls["wiki"] == []
    assert calls["telegram"] == []


async def test_a_search_action_is_a_gateway_request_about_the_previous_text(
    monkeypatch,
):
    result, calls = await _run_action(
        "find related documents and save to wiki",
        "weekly news",
        "PRIOR",
        ["wiki"],
        monkeypatch,
    )

    folded = (
        "find related documents and save to wiki\n\n"
        "Context from the previous step:\nPRIOR"
    )
    assert calls["agent"] == [
        {
            "agent_name": "gateway_agent",
            "query": folded,
            "context": {"tenant_id": "acme:acme"},
        }
    ]
    assert result == f"PROCESSED:{folded}"
    assert [saved["response"]["answer"] for saved in calls["wiki"]] == [result]


async def test_no_action_is_sent_to_the_orchestrator(monkeypatch):
    actions = [
        "summarize and save to wiki",
        "create a detailed report and send on telegram",
        "find related documents",
        "compare it with last week",
        "save to wiki",
    ]
    sent = []
    for action in actions:
        _, calls = await _run_action(
            action, "weekly news", "PRIOR", ["wiki"], monkeypatch
        )
        sent.extend(call["agent_name"] for call in calls["agent"])

    assert sent == [
        "summarizer_agent",
        "detailed_report_agent",
        "gateway_agent",
        "summarizer_agent",
    ]


# ---- delivery error ladder against a real ASGI app -----------------------


async def _deliver_telegram_against(status_code, seen):
    app = FastAPI()

    @app.post("/admin/messaging/send")
    async def _msg(body: dict):
        seen.append(body)
        if status_code != 200:
            raise HTTPException(status_code=status_code)
        return {"status": "sent"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await je._deliver_to_telegram(client, "http://test", "acme:acme", "hello world")


async def test_deliver_to_telegram_success_posts_payload(caplog):
    seen = []
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.job_executor"):
        await _deliver_telegram_against(200, seen)

    assert seen == [{"tenant_id": "acme:acme", "message": "hello world"}]
    assert "Delivered to Telegram" in caplog.text


async def test_deliver_to_telegram_accepts_enqueued_envelope(caplog):
    """The caller accepts the real /messaging/send response ({"enqueued": N})
    as success — the route and job_executor agree on the 2xx shape."""
    seen = []
    app = FastAPI()

    @app.post("/admin/messaging/send")
    async def _msg(body: dict):
        seen.append(body)
        return {"enqueued": 2}

    transport = httpx.ASGITransport(app=app)
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.job_executor"):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            await je._deliver_to_telegram(
                client, "http://test", "acme:acme", "hello world"
            )

    assert seen == [{"tenant_id": "acme:acme", "message": "hello world"}]
    assert "Delivered to Telegram" in caplog.text
    assert "Telegram delivery failed" not in caplog.text


async def test_deliver_to_telegram_404_is_skipped_not_raised(caplog):
    seen = []
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.job_executor"):
        # Must return cleanly — a missing messaging endpoint is a skip,
        # not a failure.
        await _deliver_telegram_against(404, seen)

    assert seen == [{"tenant_id": "acme:acme", "message": "hello world"}]
    assert "Messaging endpoint not available" in caplog.text
    assert "Telegram delivery failed" not in caplog.text


async def test_deliver_to_telegram_server_error_raises(caplog):
    seen = []
    # A 500 is a real delivery failure: it must RAISE so run_job fails and Argo
    # retries, not be swallowed so the job reports a message it never delivered.
    with pytest.raises(httpx.HTTPStatusError):
        await _deliver_telegram_against(500, seen)

    assert seen == [{"tenant_id": "acme:acme", "message": "hello world"}]


async def test_deliver_to_wiki_success_posts_answer_payload(caplog):
    app = FastAPI()
    seen = []

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        seen.append(body)
        return {"slug": "weekly-1"}

    transport = httpx.ASGITransport(app=app)
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.job_executor"):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            await je._deliver_to_wiki(
                client, "http://test", "acme:acme", "weekly news", "FINAL RESULT"
            )

    assert len(seen) == 1
    assert seen[0]["query"] == "weekly news"
    assert seen[0]["response"]["answer"] == "FINAL RESULT"
    assert seen[0]["tenant_id"] == "acme:acme"
    assert "Delivered to wiki: slug=weekly-1" in caplog.text


async def test_deliver_to_wiki_server_error_raises():
    app = FastAPI()

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        raise HTTPException(status_code=500)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # A lost wiki save must raise so the job fails, not be swallowed so
        # run_job reports "completed".
        with pytest.raises(httpx.HTTPStatusError):
            await je._deliver_to_wiki(
                client, "http://test", "acme:acme", "weekly news", "FINAL RESULT"
            )


def test_the_wiki_save_budget_covers_a_first_saves_schema_deploy():
    assert je.WIKI_SAVE_TIMEOUT_S == 420.0
    assert je.WIKI_SAVE_TIMEOUT_S == (
        DEPLOY_REQUEST_TIMEOUT_S[1] + SCHEMA_CONVERGENCE_TIMEOUT_S
    )


async def _slow_wiki_save(monkeypatch, budget_s: float, answer_after_s: float):
    saved = []
    release = asyncio.Event()

    async def answer_late(reader, writer):
        saved.append(await reader.read(65536))
        try:
            await asyncio.wait_for(release.wait(), timeout=answer_after_s)
        except asyncio.TimeoutError:
            pass
        body = b'{"slug": "weekly-1"}'
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
            b"content-length: %d\r\nconnection: close\r\n\r\n%s" % (len(body), body)
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer_late, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(je, "WIKI_SAVE_TIMEOUT_S", budget_s)
    try:
        async with httpx.AsyncClient() as client:
            await asyncio.wait_for(
                je._deliver_to_wiki(
                    client,
                    f"http://127.0.0.1:{port}",
                    "acme:acme",
                    "weekly news",
                    "FINAL RESULT",
                ),
                timeout=10.0,
            )
    finally:
        release.set()
        server.close()
        await server.wait_closed()
    return saved


async def test_a_wiki_save_slower_than_a_plain_write_is_delivered(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.job_executor"):
        saved = await _slow_wiki_save(monkeypatch, budget_s=5.0, answer_after_s=0.5)

    assert len(saved) == 1
    assert saved[0].startswith(b"POST /wiki/save ")
    assert [r.getMessage() for r in caplog.records] == [
        "Delivered to wiki: slug=weekly-1"
    ]


async def test_a_wiki_save_past_its_budget_fails_the_delivery(monkeypatch):
    started = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        await _slow_wiki_save(monkeypatch, budget_s=0.3, answer_after_s=5.0)
    assert 0.3 <= time.monotonic() - started < 3.0


async def _call_agent_against(response_body: dict) -> str:
    app = FastAPI()

    @app.post("/agents/gateway_agent/process")
    async def _proc(body: dict):
        return response_body

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await je._call_agent(client, "http://test", "acme:acme", "find papers")


def test_an_agent_call_of_a_job_is_given_eight_minutes():
    assert je.AGENT_CALL_TIMEOUT_S == 480.0


async def test_a_hung_agent_fails_the_call_naming_the_timeout(monkeypatch, caplog):
    release = asyncio.Event()
    accepted = []

    async def never_answer(reader, writer):
        accepted.append(await reader.read(65536))
        await release.wait()
        writer.close()

    server = await asyncio.start_server(never_answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(je, "AGENT_CALL_TIMEOUT_S", 0.3)
    started = time.monotonic()
    try:
        with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.job_executor"):
            async with httpx.AsyncClient() as client:
                with pytest.raises(httpx.ReadTimeout):
                    await asyncio.wait_for(
                        je._call_agent(client, url, "acme:acme", "find papers"),
                        timeout=10.0,
                    )
        elapsed = time.monotonic() - started
    finally:
        release.set()
        server.close()
        await server.wait_closed()

    assert accepted[0].startswith(b"POST /agents/gateway_agent/process ")
    assert 0.3 <= elapsed < 3.0, elapsed
    assert [r.getMessage() for r in caplog.records] == [
        f"Agent call to {url}/agents/gateway_agent/process failed: ReadTimeout('')"
    ]


async def test_call_agent_returns_the_answer_not_what_was_done():
    """``message`` counts the hits or names the plan; ``answer`` is what a
    person asked for, and what a wiki page or a Telegram message must hold."""
    answer = "The heap is two gigabytes. [1]\n\nSources:\n[1] [document] heap document"
    out = await _call_agent_against(
        {
            "status": "success",
            "agent": "gateway_agent",
            "message": "Found 2 results for 'vespa heap'",
            "results": [{"document_id": "heap"}],
            "written": {"status": "written", "text": "The heap is two gigabytes."},
            "answer": answer,
        }
    )
    assert out == answer


async def test_a_failing_gateway_fails_the_job_before_anything_is_delivered(
    monkeypatch, caplog
):
    app = FastAPI()
    delivered = []

    @app.post("/agents/gateway_agent/process")
    async def _proc(body: dict):
        raise HTTPException(status_code=503, detail="router down")

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        delivered.append(body)
        return {"slug": "never"}

    _serve_job(monkeypatch, app, {"query": "find papers", "post_actions": ["save"]})
    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.job_executor"):
        with pytest.raises(httpx.HTTPStatusError) as raised:
            await je.run_job("j1", "acme:acme", "http://test")

    assert raised.value.response.status_code == 503
    assert delivered == []
    assert [r.getMessage() for r in caplog.records] == [
        'Agent call failed (503): {"detail":"router down"}'
    ]


async def test_concurrent_jobs_each_save_their_own_answer(monkeypatch):
    """Every job's gateway call is held until all are in flight."""
    queries = [f"news {n}" for n in range(6)]
    together = asyncio.Barrier(len(queries))
    app = FastAPI()
    saved = []

    @app.post("/agents/gateway_agent/process")
    async def _proc(body: dict):
        await asyncio.wait_for(together.wait(), timeout=10)
        return {"message": "Found 1 results", "answer": f"about {body['query']}"}

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        saved.append((body["query"], body["response"]["answer"]))
        return {"slug": "s"}

    _serve_job(monkeypatch, app, None)
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: ["wiki"])
    await asyncio.gather(
        *(je.run_job(query, "acme:acme", "http://test") for query in queries)
    )

    assert sorted(saved) == [(query, f"about {query}") for query in queries]


async def test_a_summarizer_that_is_down_fails_the_job_and_delivers_nothing(
    monkeypatch, caplog
):
    app = FastAPI()
    delivered = []

    @app.post("/agents/gateway_agent/process")
    async def _found(body: dict):
        return {"message": "Found 1 results", "answer": "the week's papers"}

    _name_routes(app, [])

    @app.post("/agents/summarizer_agent/process")
    async def _down(body: dict):
        raise HTTPException(status_code=503, detail="summarizer down")

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        delivered.append(("wiki", body))
        return {"slug": "never"}

    @app.post("/admin/messaging/send")
    async def _msg(body: dict):
        delivered.append(("telegram", body))
        return {"status": "sent"}

    _serve_job(
        monkeypatch,
        app,
        {
            "query": "find papers",
            "post_actions": ["summarize, save to wiki and send on telegram"],
        },
    )
    monkeypatch.setattr(
        je, "_detect_deliveries", lambda action, embedder: ["wiki", "telegram"]
    )
    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.job_executor"):
        with pytest.raises(httpx.HTTPStatusError) as raised:
            await je.run_job("j1", "acme:acme", "http://test")

    assert raised.value.response.status_code == 503
    assert str(raised.value.request.url) == (
        "http://test/agents/summarizer_agent/process"
    )
    assert delivered == []
    assert [r.getMessage() for r in caplog.records] == [
        'Agent call failed (503): {"detail":"summarizer down"}'
    ]


async def test_concurrent_jobs_each_deliver_the_summary_of_their_own_text(
    monkeypatch,
):
    """Every job's summarizer call is held until all are in flight."""
    queries = [f"news {n}" for n in range(6)]
    together = asyncio.Barrier(len(queries))
    app = FastAPI()
    saved = []

    @app.post("/agents/gateway_agent/process")
    async def _found(body: dict):
        return {"message": "Found 1 results", "answer": f"about {body['query']}"}

    _name_routes(app, [])

    @app.post("/agents/summarizer_agent/process")
    async def _summarized(body: dict):
        await asyncio.wait_for(together.wait(), timeout=10)
        (item,) = body["context"]["search_results"]
        return {
            "message": "Generated summary",
            "answer": f"summary of {item['title']}: {item['description']}",
        }

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        saved.append((body["query"], body["response"]["answer"]))
        return {"slug": "s"}

    _serve_job(monkeypatch, app, None, post_actions=["summarize and save to wiki"])
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: ["wiki"])
    await asyncio.gather(
        *(je.run_job(query, "acme:acme", "http://test") for query in queries)
    )

    assert sorted(saved) == [
        (query, f"summary of {query}: about {query}") for query in queries
    ]


def _job_app(routed: dict, asked: list, named=None):
    """A runtime whose gateway routes a query to ``routed[query]`` (a reply
    with no gateway block for a query not in it) and whose agents answer
    with their own name; ``asked`` gets each route lookup, and the returned
    list each agent call as ``(agent, query)``."""
    app = FastAPI()
    ran: list = []
    _name_routes(app, asked, named)

    @app.post("/agents/{agent_name}/process")
    async def _process(agent_name: str, body: dict):
        ran.append((agent_name, body["query"]))
        reply = {"answer": f"{agent_name} on {body['query']}"}
        if agent_name == "gateway_agent" and body["query"] in routed:
            reply["gateway"] = {"modality": routed[body["query"]]}
        return reply

    return app, ran


async def test_a_jobs_answer_actions_follow_the_source_of_the_search_before_them(
    monkeypatch,
):
    again = (
        "find related videos\n\nContext from the previous step:\n"
        "summarizer_agent on summarize it"
    )
    asked: list = []
    app, ran = _job_app({"find papers": "document", again: "video"}, asked)
    _serve_job(
        monkeypatch,
        app,
        {
            "query": "find papers",
            "post_actions": [
                "summarize it",
                "find related videos",
                "create a detailed report",
            ],
        },
    )
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: [])

    await je.run_job("j1", "acme:acme", "http://test")

    assert asked == [
        {"tenant_id": "acme:acme", "form": "summary", "source": "document"},
        {"tenant_id": "acme:acme", "form": "detailed_report", "source": "video"},
    ]
    assert ran == [
        ("gateway_agent", "find papers"),
        ("summarizer_agent", "summarize it"),
        ("gateway_agent", again),
        ("detailed_report_agent", "create a detailed report"),
    ]


@pytest.mark.parametrize("routed", [{}, {"find papers": "both"}])
async def test_a_job_whose_search_names_no_one_source_asks_for_the_forms_agent(
    monkeypatch, routed
):
    asked: list = []
    app, ran = _job_app(routed, asked)
    _serve_job(
        monkeypatch, app, {"query": "find papers", "post_actions": ["summarize it"]}
    )
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: [])

    await je.run_job("j1", "acme:acme", "http://test")

    assert asked == [{"tenant_id": "acme:acme", "form": "summary"}]
    assert ran == [
        ("gateway_agent", "find papers"),
        ("summarizer_agent", "summarize it"),
    ]


@pytest.mark.parametrize(
    "status,detail",
    [
        (404, "No registered agent serves summary for document"),
        (503, {"error": "config_store_unavailable"}),
    ],
)
async def test_a_route_the_runtime_cannot_name_fails_the_job_and_delivers_nothing(
    monkeypatch, caplog, status, detail
):
    app = FastAPI()
    ran, delivered = [], []

    @app.get("/agents/route")
    async def _route():
        raise HTTPException(status_code=status, detail=detail)

    @app.post("/agents/{agent_name}/process")
    async def _process(agent_name: str, body: dict):
        ran.append(agent_name)
        return {"answer": "the week's papers", "gateway": {"modality": "document"}}

    @app.post("/wiki/save")
    async def _wiki(body: dict):
        delivered.append(body)
        return {"slug": "never"}

    _serve_job(
        monkeypatch,
        app,
        {"query": "find papers", "post_actions": ["summarize and save to wiki"]},
    )
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: ["wiki"])
    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.job_executor"):
        with pytest.raises(httpx.HTTPStatusError) as raised:
            await je.run_job("j1", "acme:acme", "http://test")

    assert raised.value.response.status_code == status
    assert str(raised.value.request.url) == (
        "http://test/agents/route?tenant_id=acme%3Aacme&form=summary&source=document"
    )
    assert (ran, delivered) == (["gateway_agent"], [])
    assert [r.getMessage() for r in caplog.records] == [
        f"Route lookup failed ({status}): "
        + json.dumps({"detail": detail}, separators=(",", ":"))
    ]


async def test_a_runtime_that_drops_the_route_lookup_fails_the_job(caplog):
    def dropped(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.job_executor"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(dropped)) as client:
            with pytest.raises(httpx.ConnectError):
                await je._route_agent(
                    client, "http://test", "acme:acme", "summary", "document"
                )

    assert [r.getMessage() for r in caplog.records] == [
        "Route lookup at http://test/agents/route for {'tenant_id': 'acme:acme', "
        "'form': 'summary', 'source': 'document'} failed: "
        "ConnectError('connection refused')"
    ]


async def test_concurrent_jobs_of_two_tenants_each_run_their_own_routes_agent(
    monkeypatch,
):
    """Every job's route lookup is held until all are in flight."""
    tenants = [f"{org}:{n}" for n in range(3) for org in ("acme", "beta")]
    together = asyncio.Barrier(len(tenants))
    app = FastAPI()
    summarized = []

    @app.get("/agents/route")
    async def _route(tenant_id: str, form: str, source: str):
        await asyncio.wait_for(together.wait(), timeout=10)
        org = tenant_id.split(":")[0]
        return {"form": form, "source": source, "agent": f"{org}_{source}_{form}"}

    @app.post("/agents/{agent_name}/process")
    async def _process(agent_name: str, body: dict):
        tenant_id = body["context"]["tenant_id"]
        if agent_name == "gateway_agent":
            source = "document" if tenant_id.startswith("acme") else "video"
            return {"answer": f"found for {tenant_id}", "gateway": {"modality": source}}
        (item,) = body["context"]["search_results"]
        summarized.append((tenant_id, agent_name, item["description"]))
        return {"answer": "summary"}

    _serve_job(monkeypatch, app, None, post_actions=["summarize it"])
    monkeypatch.setattr(je, "_detect_deliveries", lambda action, embedder: [])
    await asyncio.gather(
        *(je.run_job("news", tenant, "http://test") for tenant in tenants)
    )

    assert sorted(summarized) == sorted(
        (
            tenant,
            "acme_document_summary"
            if tenant.startswith("acme")
            else "beta_video_summary",
            f"found for {tenant}",
        )
        for tenant in tenants
    )


def _serve_job(monkeypatch, app, job, post_actions=("save to wiki",)):
    """``run_job`` reading ``job`` (one whose query is its own id, with
    ``post_actions``, when None) and calling ``app``."""

    class _Config:
        def get_config_value(self, *, config_key, **_):
            job_id = config_key.removeprefix("job_")
            return job or {"query": job_id, "post_actions": list(post_actions)}

        def get_system_config(self):
            return None

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager", _Config
    )
    monkeypatch.setattr(je, "text_embedder", lambda system_config: GEMMA)
    monkeypatch.setattr(
        je.httpx,
        "AsyncClient",
        lambda: real_client(transport=httpx.ASGITransport(app=app)),
    )


async def test_call_agent_returns_message_field():
    out = await _call_agent_against({"message": "Found 5 papers", "status": "success"})
    assert out == "Found 5 papers"


async def test_call_agent_returns_string_result():
    out = await _call_agent_against({"result": "Found 5 papers"})
    assert out == "Found 5 papers"


async def test_call_agent_unwraps_dict_result_response():
    # Some agents wrap the text one level deep; delivery must never
    # persist str(dict) into the wiki.
    out = await _call_agent_against(
        {"result": {"response": "Found 5 ColPali papers on video retrieval"}}
    )
    assert out == "Found 5 ColPali papers on video retrieval"


async def test_call_agent_unwraps_dict_result_answer():
    out = await _call_agent_against({"result": {"answer": "The answer text"}})
    assert out == "The answer text"


async def test_call_agent_sends_tenant_id_nested_in_context():
    """_call_agent must nest tenant_id inside context, not top-level — the
    /process route reads task.context["tenant_id"] (the AgentTask model has no
    top-level tenant_id field, and the dispatcher 400s without the nested one),
    so a regression to a top-level tenant_id would silently drop it."""
    captured: dict = {}
    app = FastAPI()

    @app.post("/agents/gateway_agent/process")
    async def _proc(body: dict):
        captured.update(body)
        return {"message": "ok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await je._call_agent(client, "http://test", "acme:acme", "find papers")

    # No ``answer`` setting: a job gets the automatic reply a person would.
    assert captured["context"] == {"tenant_id": "acme:acme"}
    assert "tenant_id" not in captured  # never sent top-level


# ---- main() exit-code contract -------------------------------------------


class TestMainExitCode:
    """Argo reads the container exit code to decide retry/failure: run_job
    raising must exit 1; a clean run must exit 0 (main returns, no
    SystemExit). Argparse is driven through sys.argv exactly as the
    CronWorkflow template invokes the module."""

    _ARGV = [
        "job_executor",
        "--job-id",
        "job-42",
        "--tenant-id",
        "acme:prod",
        "--runtime-url",
        "http://runtime.svc:28000",
    ]

    def test_success_returns_without_system_exit(self, monkeypatch):
        calls = []

        async def _ok(job_id, tenant_id, runtime_url):
            calls.append((job_id, tenant_id, runtime_url))

        monkeypatch.setattr(je, "run_job", _ok)
        monkeypatch.setattr("sys.argv", list(self._ARGV))

        assert je.main() is None  # returns normally → process exit code 0
        assert calls == [("job-42", "acme:prod", "http://runtime.svc:28000")]

    def test_run_job_failure_exits_1(self, monkeypatch):
        async def _boom(job_id, tenant_id, runtime_url):
            raise RuntimeError("config store unreachable")

        monkeypatch.setattr(je, "run_job", _boom)
        monkeypatch.setattr("sys.argv", list(self._ARGV))

        with pytest.raises(SystemExit) as excinfo:
            je.main()
        assert excinfo.value.code == 1

    def test_missing_required_args_exit_2(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["job_executor"])
        with pytest.raises(SystemExit) as excinfo:
            je.main()
        assert excinfo.value.code == 2  # argparse usage error


class TestDeliveryEmbeddingsColdBuildRace:
    """Two concurrent first-touches of the delivery-embedding map must both
    see the COMPLETE map and trigger exactly one build — a key-by-key fill of
    the module global let a second caller observe a truthy-but-partial dict
    and silently miss a delivery destination."""

    @pytest.mark.unit
    def test_concurrent_first_touch_sees_complete_map(self, monkeypatch):
        import threading

        monkeypatch.setattr(je, "_delivery_embeddings", {})

        first_key_written = threading.Event()
        release_build = threading.Event()
        embed_calls = []

        def slow_embed(desc, embedder, is_query):
            embed_calls.append(desc)
            if len(embed_calls) == 1:
                first_key_written.set()
                assert release_build.wait(timeout=10)
            return [1.0, 0.0]

        monkeypatch.setattr(je, "_embed_text", slow_embed)

        seen_sizes = []
        expected = len(je._DELIVERY_DESCRIPTIONS)

        def toucher():
            je._ensure_delivery_embeddings(GEMMA)
            seen_sizes.append(len(je._delivery_embeddings))

        builder = threading.Thread(target=toucher)
        builder.start()
        assert first_key_written.wait(timeout=10)

        # Second first-touch arrives mid-build; it must wait for the full
        # map, never observe a partial one.
        racer = threading.Thread(target=toucher)
        racer.start()

        release_build.set()
        builder.join(timeout=10)
        racer.join(timeout=10)

        assert seen_sizes == [expected, expected]
        # One build only — each destination embedded exactly once.
        assert len(embed_calls) == expected
