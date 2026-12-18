"""The student chat model, as the e2e cluster serves it, returns its thinking
apart from its answer.

Gemma 4 writes its thinking before the answer inside channel markers. Served
with its reasoning parser the thinking arrives in ``message.reasoning`` and
``message.content`` is the answer alone, so a caller that parses the content
(a JSON schema, a DSPy field) reads what it asked for.
"""

from __future__ import annotations

import json

import httpx
import pytest

from tests.utils.hermetic_llm import MODEL, ensure_llm

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_lm,
    pytest.mark.local_only,
]

QUESTION = "A clip shows a dog running on a beach. Which index holds it: video or code?"
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "pick",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"source": {"type": "string", "enum": ["video", "code"]}},
            "required": ["source"],
            "additionalProperties": False,
        },
    },
}


def _message(thinking: bool) -> dict:
    response = httpx.post(
        f"{ensure_llm()}/chat/completions",
        json={
            "model": MODEL.removeprefix("openai/"),
            "messages": [{"role": "user", "content": QUESTION}],
            "response_format": SCHEMA,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "temperature": 0,
            "seed": 7,
            "max_tokens": 900,
        },
        timeout=300,
    )
    assert response.status_code == 200, response.text
    return response.json()["choices"][0]["message"]


def test_thinking_arrives_apart_from_a_schema_bound_answer():
    message = _message(thinking=True)
    reasoning = message["reasoning"]

    assert json.loads(message["content"]) == {"source": "video"}
    assert ("dog" in reasoning.lower(), "<|channel>" in reasoning) == (True, False)


def test_an_answer_without_thinking_carries_no_reasoning():
    message = _message(thinking=False)

    assert (message["content"], message["reasoning"]) == ('{"source": "video"}', None)
