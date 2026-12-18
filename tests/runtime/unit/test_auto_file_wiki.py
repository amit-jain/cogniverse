"""What the dispatcher files in a tenant's wiki after a reply: a written
answer that leaves nothing unanswered and whose every sentence a cited source
supports, as one page per question. The router service is a real HTTP server
answering in the sidecar's shape, read through the real client.
"""

import asyncio
import json
import logging
from unittest.mock import MagicMock

import pytest

from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_core.common.router_vocabulary import (
    SUPPORT_CRITERIA,
    SUPPORT_INSTRUCTION,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.routers import wiki as wiki_router
from tests.core.unit.test_model_loaders import (
    GLICLASS_MODEL,
    _gliclass_answer,
    _serve_sidecar,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

LOGGER = "cogniverse_runtime.agent_dispatcher"
DRILL = "The March drill restored the search index in 41 minutes."
RULE = "Backups sit in a second region, never beside the live data."
HITS = [
    {
        "source": "document",
        "document_id": "doc-drill",
        "metadata": {"title": "drill.md", "description": DRILL},
    },
    {
        "source": "wiki",
        "document_id": "wiki-index",
        "metadata": {"title": "Index", "page_type": "index", "description": "x"},
    },
    {
        "source": "document",
        "document_id": "doc-rule",
        "metadata": {"title": "backup.md", "description": RULE},
    },
]
SENTENCES = [
    {"text": "The index took 41 minutes to restore.", "cites": [1]},
    {"text": "Backups are kept in a second region.", "cites": [2, 1]},
]


def _reply(missing="", sentences=SENTENCES):
    """A gateway reply whose answer cites the two documents of ``HITS``; the
    wiki index between them is not citable, so the rule document is [2]."""
    return {
        "answer": "Found 3 results for 'q'",
        "results": HITS,
        "written": {
            "status": "written",
            "text": " ".join(s["text"] for s in sentences),
            "sentences": sentences,
            "sources": [
                {"n": 1, "source": "document", "id": "doc-drill", "title": "drill.md"},
                {"n": 2, "source": "document", "id": "doc-rule", "title": "backup.md"},
            ],
            "missing": missing,
        },
    }


def _text(claim, source):
    return f"Claim: {claim}\nSource: {source}"


@pytest.fixture
def router_service():
    """A router service that calls a text supported unless it holds a marker
    in ``unsupported``; ``seen`` records each request's payload."""
    state = {"seen": [], "unsupported": (), "status": 200}

    def handler(path, body, authorization):
        payload = json.loads(body)
        state["seen"].append((path, payload))
        if state["status"] != 200:
            return state["status"], b'{"detail": "down"}'
        return 200, _gliclass_answer(
            predictions=[
                {"supported": 0.1, "unsupported": 0.9}
                if any(marker in text for marker in state["unsupported"])
                else {"supported": 0.9, "unsupported": 0.1}
                for text in payload["queries"]
            ]
        )

    server, url = _serve_sidecar(handler)
    state["client"] = RemoteGliclassClient(url, GLICLASS_MODEL)
    yield state
    server.shutdown()


def _dispatcher(client):
    d = object.__new__(AgentDispatcher)
    d._support_client = lambda: client
    return d


def _wiki(monkeypatch):
    wm = MagicMock()
    factory = MagicMock(return_value=wm)
    monkeypatch.setattr(wiki_router, "_wiki_manager_factory", factory)
    return wm, factory


async def _file(d, response, query="how long did the drill take"):
    await d._maybe_auto_file_wiki(
        query=query,
        response=response,
        agent_name="gateway_agent",
        tenant_id="acme:acme",
    )


@pytest.mark.asyncio
async def test_a_complete_supported_answer_is_filed_with_its_cited_items(
    monkeypatch, router_service
):
    wm, factory = _wiki(monkeypatch)

    await _file(_dispatcher(router_service["client"]), _reply())

    assert router_service["seen"] == [
        (
            "/classify",
            {
                "queries": [
                    _text(SENTENCES[0]["text"], DRILL),
                    _text(SENTENCES[1]["text"], RULE),
                    _text(SENTENCES[1]["text"], DRILL),
                ],
                "questions": [
                    {
                        "instruction": SUPPORT_INSTRUCTION,
                        "labels": SUPPORT_CRITERIA,
                        "adapter": None,
                    }
                ],
                "model": GLICLASS_MODEL,
            },
        )
    ]
    factory.assert_called_once_with("acme:acme")
    assert wm.mock_calls == [
        (
            "file_answer",
            (),
            {
                "query": "how long did the drill take",
                "answer": (
                    "The index took 41 minutes to restore. "
                    "Backups are kept in a second region."
                ),
                "sources": ["doc-drill", "doc-rule"],
                "agent_name": "gateway_agent",
            },
        )
    ]


@pytest.mark.asyncio
async def test_a_sentence_one_of_its_two_sources_supports_is_supported(
    monkeypatch, router_service
):
    wm, _ = _wiki(monkeypatch)
    router_service["unsupported"] = (_text(SENTENCES[1]["text"], DRILL),)

    await _file(_dispatcher(router_service["client"]), _reply())

    assert [call[0] for call in wm.mock_calls] == ["file_answer"]


@pytest.mark.asyncio
async def test_a_sentence_is_checked_against_each_passage_of_a_cited_item(
    monkeypatch, router_service
):
    wm, _ = _wiki(monkeypatch)
    overview = "The drill log opens with who took part."
    reply = _reply(sentences=SENTENCES[:1])
    reply["results"] = [{**HITS[0], "passages": [overview, DRILL]}, *HITS[1:]]
    router_service["unsupported"] = (overview,)

    await _file(_dispatcher(router_service["client"]), reply)

    assert [payload["queries"] for _, payload in router_service["seen"]] == [
        [_text(SENTENCES[0]["text"], overview), _text(SENTENCES[0]["text"], DRILL)]
    ]
    assert [call[0] for call in wm.mock_calls] == ["file_answer"]


@pytest.mark.asyncio
async def test_an_answer_with_an_unsupported_sentence_is_not_filed(
    monkeypatch, router_service, caplog
):
    wm, factory = _wiki(monkeypatch)
    router_service["unsupported"] = (SENTENCES[0]["text"],)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _file(_dispatcher(router_service["client"]), _reply())

    assert factory.mock_calls == []
    assert wm.mock_calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "Wiki filing skipped for gateway_agent (tenant=acme:acme): 1 of 2 "
        "sentences are not supported by a source they cite"
    ]


@pytest.mark.asyncio
async def test_an_answer_that_leaves_part_unanswered_is_not_filed_or_checked(
    monkeypatch, router_service, caplog
):
    wm, factory = _wiki(monkeypatch)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _file(
            _dispatcher(router_service["client"]),
            _reply(missing="who ran the drill"),
        )

    assert router_service["seen"] == []
    assert factory.mock_calls == []
    assert wm.mock_calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "Wiki filing skipped for gateway_agent (tenant=acme:acme): the answer "
        "leaves 'who ran the drill' unanswered"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {"answer": "Found 10 results for 'q'\n- a.mp4: a frame", "results": HITS},
        {"answer": "a", "written": {"status": "unanswered", "missing": "q"}},
        {"answer": "a", "written": {"status": "unavailable", "reason": "timeout"}},
        {"answer": "a", "written": {"status": "not_found"}},
        {"answer": "A report.", "entities": ["A", "B", "C"]},
    ],
    ids=["result-listing", "unanswered", "unavailable", "not-found", "report"],
)
async def test_a_reply_without_a_written_answer_files_nothing(
    monkeypatch, router_service, response
):
    wm, factory = _wiki(monkeypatch)

    await _file(_dispatcher(router_service["client"]), response)

    assert router_service["seen"] == []
    assert factory.mock_calls == []
    assert wm.mock_calls == []


@pytest.mark.asyncio
async def test_a_sentence_citing_nothing_is_unsupported_without_a_request(
    monkeypatch, router_service, caplog
):
    wm, _ = _wiki(monkeypatch)
    sentences = [{"text": "It took 41 minutes.", "cites": []}]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _file(_dispatcher(router_service["client"]), _reply(sentences=sentences))

    assert router_service["seen"] == []
    assert wm.mock_calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "Wiki filing skipped for gateway_agent (tenant=acme:acme): 1 of 1 "
        "sentences are not supported by a source they cite"
    ]


@pytest.mark.asyncio
async def test_a_router_service_that_fails_files_nothing_and_says_so(
    monkeypatch, router_service, caplog
):
    wm, factory = _wiki(monkeypatch)
    router_service["status"] = 503

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        await _file(_dispatcher(router_service["client"]), _reply())

    assert factory.mock_calls == []
    assert wm.mock_calls == []
    (record,) = [r for r in caplog.records if r.name == LOGGER]
    assert record.getMessage().startswith(
        "Wiki filing failed for gateway_agent (tenant=acme:acme): HTTPError: "
        "503 Server Error: Service Unavailable for url: http://127.0.0.1:"
    )
    assert record.getMessage().endswith("/classify")
    assert record.exc_info[0].__name__ == "HTTPError"


@pytest.mark.asyncio
async def test_a_deployment_without_the_router_service_files_nothing(
    monkeypatch, caplog
):
    wm, factory = _wiki(monkeypatch)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _file(_dispatcher(None), _reply())

    assert factory.mock_calls == []
    assert wm.mock_calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "Wiki filing skipped for gateway_agent (tenant=acme:acme): no gliclass "
        "inference service to check the answer with"
    ]


@pytest.mark.asyncio
async def test_a_cited_number_the_hits_do_not_hold_files_nothing_and_says_so(
    monkeypatch, router_service, caplog
):
    wm, _ = _wiki(monkeypatch)
    reply = _reply()
    reply["results"] = [HITS[2], HITS[0]]

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        await _file(_dispatcher(router_service["client"]), reply)

    assert router_service["seen"] == []
    assert wm.mock_calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "Wiki filing failed for gateway_agent (tenant=acme:acme): ValueError: "
        "written answer cites 'doc-drill' as [1], but the reply's hits hold "
        "'doc-rule' there"
    ]


@pytest.mark.asyncio
async def test_a_failed_save_is_logged_with_what_failed(
    monkeypatch, router_service, caplog
):
    wm, _ = _wiki(monkeypatch)
    wm.file_answer.side_effect = RuntimeError("vespa down")

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        await _file(_dispatcher(router_service["client"]), _reply())

    (record,) = caplog.records
    assert record.getMessage() == (
        "Wiki filing failed for gateway_agent (tenant=acme:acme): "
        "RuntimeError: vespa down"
    )
    assert record.exc_info[0] is RuntimeError


@pytest.mark.asyncio
async def test_no_wiki_factory_files_nothing_and_checks_nothing(
    monkeypatch, router_service
):
    monkeypatch.setattr(wiki_router, "_wiki_manager_factory", None)

    await _file(_dispatcher(router_service["client"]), _reply())

    assert router_service["seen"] == []


@pytest.mark.asyncio
async def test_concurrent_replies_are_each_checked_and_filed_as_themselves(
    monkeypatch, router_service
):
    """Twelve replies at once, every third with an unsupported sentence: each
    one's verdict and filed text are its own."""
    wm, _ = _wiki(monkeypatch)
    router_service["unsupported"] = tuple(f"claim {i} " for i in range(0, 12, 3))
    d = _dispatcher(router_service["client"])
    replies = [
        _reply(sentences=[{"text": f"claim {i} holds.", "cites": [1]}])
        for i in range(12)
    ]

    await asyncio.gather(
        *(_file(d, reply, query=f"question {i}") for i, reply in enumerate(replies))
    )

    filed = sorted(
        (call.kwargs["query"], call.kwargs["answer"])
        for call in wm.file_answer.call_args_list
    )
    assert filed == sorted(
        (f"question {i}", f"claim {i} holds.") for i in range(12) if i % 3
    )
    assert len(router_service["seen"]) == 12
