"""The teacher bridge against the real Claude Code CLI signed in on this host.

Each reply is bound by its schema to a small vocabulary, so what the model
answers is pinned exactly. Re-record tests/cli/data/claude_cli from these
calls when the CLI's result fields change.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import httpx
import pytest
from cogniverse_cli.teacher_bridge import (
    API_KEY_ENV,
    BridgeSettings,
    ask_cli,
    build_app,
)

pytestmark = [pytest.mark.integration, pytest.mark.local_only]

RECORDINGS = Path(__file__).resolve().parents[1] / "data" / "claude_cli"
TOKEN = "live-bridge-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _one_of(*words: str) -> dict:
    return {
        "type": "object",
        "properties": {"word": {"type": "string", "enum": list(words)}},
        "required": ["word"],
        "additionalProperties": False,
    }


def _format(schema: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}


@pytest.fixture
def settings(tmp_path) -> BridgeSettings:
    cli = shutil.which("claude")
    if cli is None:
        raise AssertionError("the claude CLI is not on PATH")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    return BridgeSettings(
        cli=cli,
        model="sonnet",
        effort="medium",
        token=TOKEN,
        work_dir=work_dir,
        env={k: v for k, v in os.environ.items() if k != API_KEY_ENV},
    )


def _client(settings: BridgeSettings) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(settings)),
        base_url="http://bridge",
        timeout=200,
    )


async def test_a_real_call_answers_inside_the_schema(settings):
    async with _client(settings) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH,
            json={
                "model": "sonnet",
                "messages": [
                    {"role": "system", "content": "You answer with one word."},
                    {
                        "role": "user",
                        "content": "Which of these is a bird: granite, heron, copper?",
                    },
                ],
                "response_format": _format(_one_of("granite", "heron", "copper")),
            },
        )

    body = response.json()
    assert response.status_code == 200, body
    assert (body["object"], body["model"], body["choices"]) == (
        "chat.completion",
        "sonnet",
        [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"word": "heron"}'},
                "finish_reason": "stop",
            }
        ],
    )
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert os.listdir(settings.work_dir) == []


async def test_earlier_turns_reach_the_model(settings):
    async with _client(settings) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH,
            json={
                "model": "sonnet",
                "messages": [
                    {"role": "user", "content": "My code word is stork."},
                    {"role": "assistant", "content": "Noted."},
                    {"role": "user", "content": "Which word did I give you?"},
                ],
                "response_format": _format(_one_of("heron", "egret", "stork")),
            },
        )

    assert response.status_code == 200, response.json()
    assert response.json()["choices"][0]["message"]["content"] == '{"word": "stork"}'


async def test_the_real_result_has_the_fields_the_recordings_hold(settings):
    structured = await ask_cli(
        settings, "You answer with one word.", "Say pong.", _one_of("pong")
    )
    text = await ask_cli(
        settings, "You answer with one word, lower case.", "Say pong.", None
    )

    assert (structured["structured_output"], text["result"]) == (
        {"word": "pong"},
        "pong",
    )
    assert {
        "structured": set(structured),
        "text": set(text),
    } == {
        name: set(json.loads((RECORDINGS / f"{name}.json").read_text()))
        for name in ("structured", "text")
    }


async def test_a_cli_without_its_sign_in_fails_the_request(settings, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    signed_out = BridgeSettings(
        **{
            **settings.__dict__,
            "env": {**settings.env, "HOME": str(home)},
        }
    )
    async with _client(signed_out) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH,
            json={"model": "sonnet", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert (response.status_code, response.json()) == (
        502,
        {
            "error": {
                "message": "Not logged in · Please run /login",
                "type": "claude_cli_error",
                "code": 502,
                "reason": "no_credential",
            }
        },
    )
