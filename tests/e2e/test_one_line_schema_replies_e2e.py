"""The served chat model writes a schema-bound reply as one line of JSON.

The chart starts every chat engine with ``--structured-outputs-config
{"backend":"xgrammar","disable_any_whitespace":true}``. Each request below
goes to the chat pod itself with the schema the product sends for the
signature (``signature_response_format``), so what is pinned is the reply the
engine's grammar allows: byte for byte the compact dump of the object it
parses to.
"""

from __future__ import annotations

import json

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
ITEMS = (
    "[1] document: Gate log - The north gate was repaired on Tuesday.\n"
    "[2] document: Crew sheet - Mara Voss repaired the north gate."
)
REQUESTS = {
    CitedAnswerSignature: (
        "Answer the request from the numbered items alone, one sentence per "
        "item used.\n\nrequest: who repaired the north gate, and when\n\n"
        f"items:\n{ITEMS}"
    ),
    AnswerAdditionSignature: (
        "Add the sentences the new items support to the answer so far.\n\n"
        "request: who repaired the north gate, and when\n\n"
        "answer_so_far: The north gate was repaired on Tuesday.\n\n"
        "lacking: who repaired the gate\n\n"
        "items:\n[1] document: Crew sheet - Mara Voss repaired the north gate."
    ),
    SearchPlanSignature: (
        "Plan two further searches for the request.\n\n"
        "collections:\ndocument = Documents\ncode = Code\n\n"
        "request: compare the gate repair log with the code that records it\n\n"
        f"found:\n{ITEMS}\n\npast_outcomes:\n\nmissing:"
    ),
}


def _served_model() -> str:
    models = httpx.get(f"{CHAT}/models", timeout=30.0)
    assert models.status_code == 200, models.text
    return models.json()["data"][0]["id"]


def _completion(response_format: dict, user: str) -> httpx.Response:
    return httpx.post(
        f"{CHAT}/chat/completions",
        json={
            "model": _served_model(),
            "messages": [{"role": "user", "content": user}],
            "response_format": response_format,
            "max_tokens": 400,
            "temperature": 0.0,
        },
        timeout=REPLY_TIMEOUT_S,
    )


@pytest.mark.e2e
@pytest.mark.parametrize(
    "signature", list(REQUESTS), ids=[signature.__name__ for signature in REQUESTS]
)
def test_a_schema_bound_reply_is_the_compact_dump_of_its_object(signature):
    reply = _completion(signature_response_format(signature), REQUESTS[signature])
    assert reply.status_code == 200, reply.text
    choice = reply.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    written = choice["message"]["content"]

    assert written == json.dumps(
        json.loads(written), separators=(",", ":"), ensure_ascii=False
    )
    assert list(StructuredJSONAdapter().parse(signature, written)) == list(
        signature.output_fields
    )


@pytest.mark.e2e
def test_a_schema_the_grammar_cannot_hold_is_refused_not_written_another_way():
    """The engine is bound to one grammar backend, so a schema it cannot
    compile is a refused request naming the constraint, never a reply written
    under a backend that keeps the layout whitespace."""
    response_format = signature_response_format(CitedAnswerSignature)
    schema = response_format["json_schema"]["schema"]
    schema["$defs"]["CitedSentence"]["properties"]["cites"]["uniqueItems"] = True

    reply = _completion(response_format, REQUESTS[CitedAnswerSignature])

    assert reply.status_code == 400, reply.text
    assert "xgrammar" in reply.json()["error"]["message"]
