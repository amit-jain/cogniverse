"""The served chat model answers a schema-bound request in its schema's fields.

Each request goes to the chat pod itself, as the product's adapter writes it
and with the schema the product sends (``signature_response_format``). A reply
that fits the schema can still say nothing: an engine told to leave out layout
whitespace starts a sentence with ":" or writes nothing else. It does so on
requests as long as the product's, so the written answers are asked for with
three recorded ones (``data/query_path/writer_requests.json``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from cogniverse_agents.cited_answer_agent import (
    AnswerAdditionSignature,
    CitedAnswerSignature,
)
from cogniverse_agents.search_plan_agent import SearchPlanSignature
from cogniverse_foundation.dspy import (
    StructuredJSONAdapter,
    signature_response_format,
)

# vllm_llm_student's host port (tests/e2e/cluster.py E2E_HOST_PORTS).
CHAT = "http://localhost:33910/v1"
REPLY_TIMEOUT_S = 300.0
DOUGH = (
    "video: v_kneading_dough.mkv - A person is using their hands and a knife to "
    "knead and shape a piece of dough on a floured wooden surface. When it's "
    "ready to stop kneading, the dough should be shiny and smooth."
)
CAPTION = (
    "wiki: Session — What caption did we agree for the discus clip? - The caption "
    "is 'Eight seconds in the cage'. It was approved for the athletics page."
)
WRITER_REQUESTS = json.loads(
    (Path(__file__).parent / "data/query_path/writer_requests.json").read_text()
)
REQUESTS = {
    AnswerAdditionSignature: {
        "request": (
            "what did the reranker trial gain, and what caption did we agree for "
            "the discus clip"
        ),
        "answer_so_far": (
            "Reranking moved the right page to first place for 7 of 9 failed questions."
        ),
        "lacking": "caption agreed for the discus clip",
        "items": f"[1] {CAPTION}\n[2] {DOUGH}",
    },
    SearchPlanSignature: {
        "request": "compare how the dough is kneaded with how the discus is thrown",
        "collections": "video = Video clips\ndocument = Documents",
        "found": f"[1] {DOUGH}",
        "past_outcomes": "",
        "missing": "",
    },
}


def _served_model() -> str:
    models = httpx.get(f"{CHAT}/models", timeout=30.0)
    assert models.status_code == 200, models.text
    return models.json()["data"][0]["id"]


def _completion(signature, inputs: dict) -> httpx.Response:
    """The request as the product's adapter writes it, with its schema."""
    return httpx.post(
        f"{CHAT}/chat/completions",
        json={
            "model": _served_model(),
            "messages": StructuredJSONAdapter().format(
                signature, demos=[], inputs=inputs
            ),
            "response_format": signature_response_format(signature),
            "max_tokens": 700,
            "temperature": 0.0,
        },
        timeout=REPLY_TIMEOUT_S,
    )


def _written(signature, inputs: dict) -> dict:
    reply = _completion(signature, inputs)
    assert reply.status_code == 200, reply.text
    choice = reply.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    written = choice["message"]["content"]
    assert list(StructuredJSONAdapter().parse(signature, written)) == list(
        signature.output_fields
    )
    return json.loads(written)


def _said(reply: dict, facts: list[str]) -> dict:
    """The facts a reply states and the sentences that do not start as one."""
    texts = [sentence["text"] for sentence in reply["sentences"]]
    told = " ".join(texts).lower()
    return {
        "facts": [fact for fact in facts if fact.lower() in told],
        "malformed": [text for text in texts if not re.match(r"[`\"'(]?\w", text)],
        "missing": reply["missing"],
    }


@pytest.mark.e2e
@pytest.mark.parametrize(
    "recorded", WRITER_REQUESTS, ids=[r["request"] for r in WRITER_REQUESTS]
)
def test_a_written_answer_states_the_facts_its_items_hold(recorded):
    reply = _written(
        CitedAnswerSignature,
        {"request": recorded["request"], "items": recorded["items"]},
    )
    assert _said(reply, recorded["facts"]) == {
        "facts": recorded["facts"],
        "malformed": [],
        "missing": "",
    }, reply


def test_a_reply_that_says_nothing_is_told_from_an_answer():
    """Replies the served model wrote with layout whitespace forbidden."""
    lift, trial, _ = WRITER_REQUESTS
    colon_first = (
        ": The coach called the barbell clip a clean and jerk with a soft lockout."
    )
    assert _said(
        {"sentences": [{"text": colon_first, "cites": [3]}], "missing": ""},
        lift["facts"],
    ) == {"facts": lift["facts"], "malformed": [colon_first], "missing": ""}
    assert _said(
        {"sentences": [{"text": ":", "cites": [1]}], "missing": ""}, trial["facts"]
    ) == {"facts": [], "malformed": [":"], "missing": ""}


@pytest.mark.e2e
def test_an_added_answer_states_what_was_lacking():
    reply = _written(AnswerAdditionSignature, REQUESTS[AnswerAdditionSignature])
    caption = "Eight seconds in the cage"
    assert _said(reply, [caption]) == {
        "facts": [caption],
        "malformed": [],
        "missing": "",
    }, reply
    assert {cite for s in reply["sentences"] for cite in s["cites"]} == {1}, reply


@pytest.mark.e2e
def test_a_planned_search_names_what_was_not_found():
    reply = _written(SearchPlanSignature, REQUESTS[SearchPlanSignature])
    assert reply["wants"] == "written", reply
    assert [
        search["query"]
        for search in reply["searches"]
        if "discus" not in search["query"].lower()
    ] == [], reply
    assert {search["source"] for search in reply["searches"]} <= {"video", "document"}
    assert reply["searches"] != [], reply
