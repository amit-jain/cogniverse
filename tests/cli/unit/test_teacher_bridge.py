"""The teacher bridge: chat requests answered by the Claude Code CLI.

The CLI here is a stand-in executable that replays replies recorded from the
real ``claude`` (tests/cli/data/claude_cli) and logs how it was called. The
real CLI is exercised in tests/cli/integration/test_teacher_bridge_live.py.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from cogniverse_cli.main import cli
from cogniverse_cli.teacher_bridge import (
    API_KEY_ENV,
    CLI_FLAGS,
    NO_SYSTEM_MESSAGE,
    TOKENS_PER_MESSAGE,
    TRANSCRIPT_HEAD,
    TRANSCRIPT_TAIL,
    BridgeSettings,
    build_app,
)

RECORDINGS = Path(__file__).resolve().parents[1] / "data" / "claude_cli"
TOKEN = "bridge-test-token"
SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {"type": "array", "items": {"type": "object"}},
        "missing": {"type": "string"},
    },
    "required": ["sentences", "missing"],
}
RESULT_FIELDS = {
    "api_error_status",
    "duration_api_ms",
    "duration_ms",
    "fast_mode_disabled_reason",
    "fast_mode_state",
    "is_error",
    "modelUsage",
    "num_turns",
    "permission_denials",
    "queued_turn_count",
    "result",
    "result_index",
    "safety_stops",
    "session_id",
    "stop_reason",
    "subagent_stats",
    "subtype",
    "terminal_reason",
    "total_cost_usd",
    "type",
    "usage",
    "uuid",
}
ANSWERED_FIELDS = {
    "credential_expires_at",
    "first_content_frame_ms",
    "time_to_request_ms",
    "ttft_ms",
    "ttft_stream_ms",
}

STAND_IN = """#!{python}
import json, os, pathlib, sys, time

argv = sys.argv[1:]
plan = json.loads(pathlib.Path(os.environ["BRIDGE_TEST_PLAN"]).read_text())
log = pathlib.Path(os.environ["BRIDGE_TEST_LOG"])
prompt = sys.stdin.read()
at = argv.index("--system-prompt-file") + 1
system = pathlib.Path(argv[at]).read_text()
argv[at] = "<system>"


def note(event):
    with log.open("a") as out:
        out.write(json.dumps(event) + "\\n")


note({{"event": "start", "pid": os.getpid(), "argv": argv, "stdin": prompt,
      "system": system, "cwd": os.getcwd(), "cwd_entries": os.listdir("."),
      "api_key": os.environ.get("ANTHROPIC_API_KEY"), "at": time.time()}})
if plan["mode"] == "hang":
    time.sleep(120)
time.sleep(plan.get("delay", 0))
note({{"event": "end", "pid": os.getpid(), "at": time.time()}})
if plan["mode"] == "garbage":
    sys.stderr.write("boom")
    print("not a result")
else:
    reply = dict(plan["reply"])
    if plan["mode"] == "echo":
        reply["result"] = prompt
    print(json.dumps(reply))
sys.exit(plan.get("exit", 0))
"""


def _recording(name: str) -> dict:
    return json.loads((RECORDINGS / f"{name}.json").read_text())


class StandIn:
    """A ``claude`` executable that answers as ``plan`` says."""

    def __init__(self, root: Path) -> None:
        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        self.path = self.bin_dir / "claude"
        self.path.write_text(STAND_IN.format(python=sys.executable))
        self.path.chmod(0o755)
        self.plan_file = root / "plan.json"
        self.log_file = root / "calls.jsonl"
        self.work_dir = root / "work"
        self.work_dir.mkdir()
        self.env = {
            "BRIDGE_TEST_PLAN": str(self.plan_file),
            "BRIDGE_TEST_LOG": str(self.log_file),
        }

    def plan(self, mode: str = "reply", reply: dict | None = None, **rest) -> None:
        self.plan_file.write_text(json.dumps({"mode": mode, "reply": reply, **rest}))

    def events(self) -> list[dict]:
        if not self.log_file.exists():
            return []
        return [json.loads(line) for line in self.log_file.read_text().splitlines()]

    def calls(self) -> list[dict]:
        return [
            {
                key: event[key]
                for key in ("argv", "stdin", "system", "cwd", "cwd_entries")
            }
            for event in self.events()
            if event["event"] == "start"
        ]

    def settings(self, **overrides) -> BridgeSettings:
        values = dict(
            cli=str(self.path),
            model="sonnet",
            effort="medium",
            token=TOKEN,
            work_dir=self.work_dir,
            env=self.env,
        )
        return BridgeSettings(**{**values, **overrides})


@pytest.fixture
def stand_in(tmp_path) -> StandIn:
    return StandIn(tmp_path)


def _client(settings: BridgeSettings, today=None) -> httpx.AsyncClient:
    app = build_app(settings) if today is None else build_app(settings, today)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://bridge"
    )


def _chat(messages, **rest) -> dict:
    return {"model": "sonnet", "messages": messages, **rest}


AUTH = {"Authorization": f"Bearer {TOKEN}"}
ASKED = [
    {"role": "system", "content": "Write cited answers."},
    {"role": "user", "content": "When was the gate repaired?"},
]


def _argv(*extra: str) -> list[str]:
    return [
        *CLI_FLAGS,
        "--model",
        "sonnet",
        "--effort",
        "medium",
        "--system-prompt-file",
        "<system>",
        *extra,
    ]


def _completion(recorded: dict, content: str) -> dict:
    usage = recorded["usage"]
    prompt_tokens = (
        usage["input_tokens"]
        + usage["cache_creation_input_tokens"]
        + usage["cache_read_input_tokens"]
    )
    return {
        "id": f"chatcmpl-{recorded['session_id']}",
        "object": "chat.completion",
        "model": "sonnet",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": usage["output_tokens"],
            "total_tokens": prompt_tokens + usage["output_tokens"],
        },
    }


class TestRecordedReplies:
    def test_the_recordings_hold_the_four_replies_with_their_fields(self):
        fields = {
            path.stem: set(json.loads(path.read_text()))
            for path in sorted(RECORDINGS.glob("*.json"))
        }
        assert fields == {
            "text": RESULT_FIELDS | ANSWERED_FIELDS,
            "structured": RESULT_FIELDS | ANSWERED_FIELDS | {"structured_output"},
            "not_signed_in": RESULT_FIELDS | {"api_error"},
            "unknown_model": RESULT_FIELDS
            | {"api_error_type", "credential_expires_at"},
        }

    def test_the_recordings_say_what_the_bridge_reads_from_them(self):
        read = {
            name: {
                key: _recording(name).get(key)
                for key in (
                    "type",
                    "is_error",
                    "api_error_status",
                    "api_error",
                    "api_error_type",
                )
            }
            for name in ("text", "structured", "not_signed_in", "unknown_model")
        }
        answered = {
            "type": "result",
            "is_error": False,
            "api_error_status": None,
            "api_error": None,
            "api_error_type": None,
        }
        assert read == {
            "text": answered,
            "structured": answered,
            "not_signed_in": {
                **answered,
                "is_error": True,
                "api_error": "no_credential",
            },
            "unknown_model": {
                **answered,
                "is_error": True,
                "api_error_status": 404,
                "api_error_type": "not_found_error",
            },
        }
        assert _recording("text")["result"] == "pong"
        assert _recording("structured")["structured_output"] == {
            "sentences": [{"text": "The gate was repaired on Tuesday.", "cites": [1]}],
            "missing": (
                "The items do not say who repaired the gate. They also give no "
                "specific date for the Tuesday mentioned."
            ),
        }
        assert {
            name: (
                _recording(name)["usage"]["input_tokens"],
                _recording(name)["usage"]["cache_creation_input_tokens"],
                _recording(name)["usage"]["cache_read_input_tokens"],
                _recording(name)["usage"]["output_tokens"],
            )
            for name in ("text", "structured")
        } == {"text": (2, 580, 0, 4), "structured": (2, 1226, 0, 134)}


class TestCliCall:
    def test_every_call_turns_off_tools_customisation_and_stored_sessions(self):
        assert CLI_FLAGS == (
            "--print",
            "--safe-mode",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--tools",
            "",
            "--output-format",
            "json",
            "--no-session-persistence",
        )


class TestChat:
    async def test_a_schema_request_is_one_cli_call_and_its_structured_reply(
        self, stand_in
    ):
        recorded = _recording("structured")
        stand_in.plan(reply=recorded)
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=_chat(
                    ASKED,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "answer", "schema": SCHEMA},
                    },
                    temperature=0.7,
                    max_tokens=50,
                ),
            )

        assert response.status_code == 200
        assert response.json() == _completion(
            recorded, json.dumps(recorded["structured_output"])
        )
        assert stand_in.calls() == [
            {
                "argv": _argv("--json-schema", json.dumps(SCHEMA)),
                "stdin": "When was the gate repaired?",
                "system": "Write cited answers.",
                "cwd": str(stand_in.work_dir),
                "cwd_entries": [],
            }
        ]

    async def test_a_request_with_no_format_gets_the_text_reply(self, stand_in):
        recorded = _recording("text")
        stand_in.plan(reply=recorded)
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED)
            )

        assert response.status_code == 200
        assert response.json() == _completion(recorded, "pong")
        assert [call["argv"] for call in stand_in.calls()] == [_argv()]

    async def test_a_json_object_format_asks_for_any_object(self, stand_in):
        recorded = _recording("structured")
        stand_in.plan(reply=recorded)
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=_chat(ASKED, response_format={"type": "json_object"}),
            )

        assert response.status_code == 200
        assert [call["argv"] for call in stand_in.calls()] == [
            _argv("--json-schema", '{"type": "object"}')
        ]

    async def test_earlier_turns_are_written_out_above_the_last_message(self, stand_in):
        stand_in.plan(reply=_recording("text"))
        messages = [
            {"role": "system", "content": "Rule one."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "system", "content": "Rule two."},
            {"role": "user", "content": [{"type": "text", "text": "second question"}]},
        ]
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(messages)
            )

        assert response.status_code == 200
        assert [(call["system"], call["stdin"]) for call in stand_in.calls()] == [
            (
                "Rule one.\n\nRule two.",
                f"{TRANSCRIPT_HEAD}\n\n[user]\nfirst question\n\n[assistant]\n"
                f"first answer\n\n{TRANSCRIPT_TAIL}\n\nsecond question",
            )
        ]

    async def test_a_request_with_no_system_message_gets_the_stock_one(self, stand_in):
        stand_in.plan(reply=_recording("text"))
        async with _client(stand_in.settings()) as client:
            await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=_chat([{"role": "user", "content": "hello"}]),
            )

        assert [(call["system"], call["stdin"]) for call in stand_in.calls()] == [
            (NO_SYSTEM_MESSAGE, "hello")
        ]

    async def test_the_cli_runs_with_the_model_and_effort_it_is_set_to(self, stand_in):
        stand_in.plan(reply=_recording("text"))
        settings = stand_in.settings(model="opus", effort="high")
        async with _client(settings) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "opus", "messages": ASKED},
            )

        assert response.json()["model"] == "opus"
        assert [call["argv"] for call in stand_in.calls()] == [
            [
                *CLI_FLAGS,
                "--model",
                "opus",
                "--effort",
                "high",
                "--system-prompt-file",
                "<system>",
            ]
        ]


class TestRefusedRequests:
    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}],
        ids=["no-token", "wrong-token", "no-bearer-prefix"],
    )
    async def test_a_request_without_the_token_never_reaches_the_cli(
        self, stand_in, headers
    ):
        stand_in.plan(reply=_recording("text"))
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions", headers=headers, json=_chat(ASKED)
            )

        assert (response.status_code, response.json()) == (
            401,
            {
                "error": {
                    "message": "a valid bearer token is required",
                    "type": "authentication_error",
                    "code": 401,
                }
            },
        )
        assert stand_in.calls() == []

    @pytest.mark.parametrize(
        ("body", "status", "kind", "message"),
        [
            (
                {"model": "haiku", "messages": ASKED},
                404,
                "model_not_found",
                "this endpoint serves 'sonnet', not 'haiku'",
            ),
            (
                _chat(ASKED, stream=True),
                400,
                "invalid_request_error",
                "streaming is not supported",
            ),
            (
                _chat(ASKED, n=2),
                400,
                "invalid_request_error",
                "only one choice per request is supported",
            ),
            (
                _chat([]),
                400,
                "invalid_request_error",
                "messages must be a non-empty list",
            ),
            (
                _chat([{"role": "tool", "content": "x"}]),
                400,
                "invalid_request_error",
                "unsupported message role 'tool'",
            ),
            (
                _chat([{"role": "assistant", "content": "x"}]),
                400,
                "invalid_request_error",
                "the last message must be a user message",
            ),
            (
                _chat(
                    [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {}}],
                        }
                    ]
                ),
                400,
                "invalid_request_error",
                "only text message content is supported",
            ),
            (
                _chat(ASKED, response_format={"type": "grammar"}),
                400,
                "invalid_request_error",
                "unsupported response_format {'type': 'grammar'}",
            ),
        ],
        ids=[
            "other-model",
            "stream",
            "two-choices",
            "no-messages",
            "tool-role",
            "assistant-last",
            "image",
            "format",
        ],
    )
    async def test_a_request_the_cli_cannot_serve_is_refused_before_any_call(
        self, stand_in, body, status, kind, message
    ):
        stand_in.plan(reply=_recording("text"))
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions", headers=AUTH, json=body
            )

        assert (response.status_code, response.json()) == (
            status,
            {"error": {"message": message, "type": kind, "code": status}},
        )
        assert stand_in.calls() == []

    async def test_a_body_that_is_not_json_is_refused(self, stand_in):
        async with _client(stand_in.settings()) as client:
            response = await client.post(
                "/v1/chat/completions", headers=AUTH, content=b"{not json"
            )

        assert (response.status_code, response.json()) == (
            400,
            {
                "error": {
                    "message": "the body must be a JSON object",
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )


class TestProbes:
    async def test_health_models_and_token_count_need_no_token(self, stand_in):
        messages = [
            {"role": "system", "content": "héllo"},
            {"role": "user", "content": "four"},
        ]
        async with _client(stand_in.settings(context_window=1234)) as client:
            health = await client.get("/health")
            models = await client.get("/v1/models")
            counted = await client.post(
                "/tokenize", json={"model": "sonnet", "messages": messages}
            )

        assert (health.status_code, health.json()) == (200, {"status": "ok"})
        assert (models.status_code, models.json()) == (
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": "sonnet",
                        "object": "model",
                        "owned_by": "claude-code",
                        "max_model_len": 1234,
                    }
                ],
            },
        )
        assert TOKENS_PER_MESSAGE == 8
        assert (counted.status_code, counted.json()) == (
            200,
            {"count": 6 + 8 + 4 + 8, "max_model_len": 1234},
        )
        assert stand_in.calls() == []

    async def test_a_token_count_without_messages_is_refused(self, stand_in):
        async with _client(stand_in.settings()) as client:
            response = await client.post("/tokenize", json={"model": "sonnet"})

        assert (response.status_code, response.json()) == (
            400,
            {
                "error": {
                    "message": "messages must be a list",
                    "type": "invalid_request_error",
                    "code": 400,
                }
            },
        )


class TestCliFailures:
    async def _ask(self, settings: BridgeSettings, **rest) -> httpx.Response:
        async with _client(settings) as client:
            return await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED, **rest)
            )

    async def test_a_cli_that_is_not_signed_in_fails_the_request(self, stand_in):
        stand_in.plan(reply=_recording("not_signed_in"), exit=1)

        response = await self._ask(stand_in.settings())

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

    async def test_an_error_the_model_api_reported_keeps_its_reason(self, stand_in):
        stand_in.plan(reply=_recording("unknown_model"), exit=1)

        response = await self._ask(stand_in.settings())

        assert (response.status_code, response.json()) == (
            502,
            {
                "error": {
                    "message": (
                        "There's an issue with the selected model "
                        "(no-such-model-xyz). It may not exist or you may not "
                        "have access to it. Run --model to pick a different model."
                    ),
                    "type": "claude_cli_error",
                    "code": 502,
                    "reason": "not_found_error",
                }
            },
        )

    async def test_a_429_from_the_model_api_is_a_429(self, stand_in):
        limited = {
            **_recording("unknown_model"),
            "api_error_status": 429,
            "api_error_type": "rate_limit_error",
            "result": "You've hit your session limit",
        }
        stand_in.plan(reply=limited, exit=1)

        response = await self._ask(stand_in.settings())

        assert (response.status_code, response.json()) == (
            429,
            {
                "error": {
                    "message": "You've hit your session limit",
                    "type": "claude_cli_error",
                    "code": 429,
                    "reason": "rate_limit_error",
                }
            },
        )

    async def test_an_error_reply_with_exit_zero_still_fails(self, stand_in):
        stand_in.plan(reply=_recording("not_signed_in"), exit=0)

        response = await self._ask(stand_in.settings())

        assert (response.status_code, response.json()["error"]["message"]) == (
            502,
            "Not logged in · Please run /login",
        )

    async def test_a_cli_that_prints_no_result_fails_with_its_stderr(self, stand_in):
        stand_in.plan(mode="garbage", exit=3)

        response = await self._ask(stand_in.settings())

        assert (response.status_code, response.json()) == (
            502,
            {
                "error": {
                    "message": f"{stand_in.path} exited 3 without a result: boom",
                    "type": "claude_cli_error",
                    "code": 502,
                }
            },
        )

    async def test_a_text_reply_to_a_schema_request_fails(self, stand_in):
        stand_in.plan(reply=_recording("text"))

        response = await self._ask(
            stand_in.settings(),
            response_format={"type": "json_schema", "json_schema": {"schema": SCHEMA}},
        )

        assert (response.status_code, response.json()) == (
            502,
            {
                "error": {
                    "message": "the CLI's result carries no structured output",
                    "type": "claude_cli_error",
                    "code": 502,
                }
            },
        )

    async def test_a_cli_that_is_gone_fails_the_request(self, stand_in, tmp_path):
        missing = tmp_path / "nowhere" / "claude"

        response = await self._ask(stand_in.settings(cli=str(missing)))

        assert (response.status_code, response.json()) == (
            502,
            {
                "error": {
                    "message": (
                        f"{missing} could not be started: [Errno 2] No such file "
                        f"or directory: '{missing}'"
                    ),
                    "type": "claude_cli_error",
                    "code": 502,
                }
            },
        )

    async def test_a_cli_that_hangs_is_killed_at_the_deadline(self, stand_in):
        stand_in.plan(mode="hang")
        began = time.monotonic()

        response = await self._ask(stand_in.settings(call_timeout_s=1.0))

        assert (response.status_code, response.json()) == (
            504,
            {
                "error": {
                    "message": f"{stand_in.path} gave no answer within 1 s",
                    "type": "claude_cli_timeout",
                    "code": 504,
                }
            },
        )
        assert time.monotonic() - began < 10
        (started,) = stand_in.events()
        with pytest.raises(ProcessLookupError):
            os.kill(started["pid"], 0)


def _peak_overlap(events: list[dict]) -> int:
    marks = sorted(
        (event["at"], 1 if event["event"] == "start" else -1) for event in events
    )
    running = peak = 0
    for _, step in marks:
        running += step
        peak = max(peak, running)
    return peak


class TestConcurrencyAndCap:
    async def test_eight_requests_at_once_run_two_cli_calls_at_a_time(self, stand_in):
        stand_in.plan(mode="echo", reply=_recording("text"), delay=0.4)
        barrier = asyncio.Barrier(8)

        async def ask(client, number: int) -> tuple[int, str]:
            await barrier.wait()
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=_chat([{"role": "user", "content": f"question {number}"}]),
            )
            return response.status_code, response.json()["choices"][0]["message"][
                "content"
            ]

        async with _client(stand_in.settings(max_concurrent=2)) as client:
            answers = await asyncio.gather(*(ask(client, n) for n in range(8)))

        assert answers == [(200, f"question {n}") for n in range(8)]
        events = stand_in.events()
        assert sorted(call["stdin"] for call in stand_in.calls()) == sorted(
            f"question {n}" for n in range(8)
        )
        assert _peak_overlap(events) == 2

    async def test_the_cap_stops_calls_until_the_next_day(self, stand_in):
        stand_in.plan(reply=_recording("text"))
        days = [date(2026, 12, 7)]
        async with _client(stand_in.settings(daily_calls=3), lambda: days[0]) as client:
            first_day = [
                await client.post(
                    "/v1/chat/completions", headers=AUTH, json=_chat(ASKED)
                )
                for _ in range(4)
            ]
            calls_on_first_day = len(stand_in.calls())
            days[0] = date(2026, 12, 8)
            next_day = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED)
            )

        assert [response.status_code for response in first_day] == [200, 200, 200, 429]
        assert first_day[3].json() == {
            "error": {
                "message": (
                    "this endpoint has started its 3 calls for 2026-12-07 (UTC)"
                ),
                "type": "call_cap_reached",
                "code": 429,
            }
        }
        assert (calls_on_first_day, next_day.status_code, len(stand_in.calls())) == (
            3,
            200,
            4,
        )

    async def test_eight_requests_at_once_cannot_pass_a_cap_of_three(self, stand_in):
        stand_in.plan(reply=_recording("text"), delay=0.1)
        barrier = asyncio.Barrier(8)

        async def ask(client) -> int:
            await barrier.wait()
            response = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED)
            )
            return response.status_code

        async with _client(stand_in.settings(daily_calls=3)) as client:
            statuses = await asyncio.gather(*(ask(client) for _ in range(8)))

        assert sorted(statuses) == [200, 200, 200, 429, 429, 429, 429, 429]
        assert len(stand_in.calls()) == 3

    async def test_a_refused_request_does_not_count_toward_the_cap(self, stand_in):
        stand_in.plan(reply=_recording("text"))
        async with _client(stand_in.settings(daily_calls=1)) as client:
            refused = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED, stream=True)
            )
            unauthorised = await client.post("/v1/chat/completions", json=_chat(ASKED))
            served = await client.post(
                "/v1/chat/completions", headers=AUTH, json=_chat(ASKED)
            )

        assert (refused.status_code, unauthorised.status_code, served.status_code) == (
            400,
            401,
            200,
        )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TestServeCommand:
    def _token_file(self, tmp_path, token: str = TOKEN) -> Path:
        path = tmp_path / "token"
        path.write_text(token + "\n")
        return path

    def test_it_refuses_to_start_with_an_api_key_in_the_environment(
        self, stand_in, tmp_path
    ):
        result = CliRunner().invoke(
            cli,
            [
                "teacher-bridge",
                "serve",
                "--token-file",
                str(self._token_file(tmp_path)),
            ],
            env={"PATH": str(stand_in.bin_dir), API_KEY_ENV: "sk-test"},
        )

        assert (result.exit_code, result.output) == (
            1,
            "Error: ANTHROPIC_API_KEY is set: the CLI would bill that key instead "
            "of the sign-in on this host. Unset it and start again.\n",
        )

    def test_it_refuses_to_start_without_the_cli(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()

        result = CliRunner().invoke(
            cli,
            [
                "teacher-bridge",
                "serve",
                "--token-file",
                str(self._token_file(tmp_path)),
            ],
            env={"PATH": str(empty), API_KEY_ENV: ""},
        )

        assert (result.exit_code, result.output) == (
            1,
            "Error: the claude CLI is not on PATH\n",
        )

    def test_it_refuses_an_empty_token_file(self, stand_in, tmp_path):
        token_file = self._token_file(tmp_path, token="")

        result = CliRunner().invoke(
            cli,
            ["teacher-bridge", "serve", "--token-file", str(token_file)],
            env={"PATH": str(stand_in.bin_dir), API_KEY_ENV: ""},
        )

        assert (result.exit_code, result.output) == (
            1,
            f"Error: {token_file} holds no token\n",
        )

    def test_the_started_server_answers_a_chat_through_the_cli_on_path(
        self, stand_in, tmp_path
    ):
        recorded = _recording("text")
        stand_in.plan(reply=recorded)
        port = _free_port()
        env = {
            **{k: v for k, v in os.environ.items() if k != API_KEY_ENV},
            **stand_in.env,
            "PATH": f"{stand_in.bin_dir}{os.pathsep}{os.environ['PATH']}",
        }
        server = subprocess.Popen(
            [
                str(Path(sys.executable).parent / "cogniverse"),
                "teacher-bridge",
                "serve",
                "--port",
                str(port),
                "--token-file",
                str(self._token_file(tmp_path)),
                "--effort",
                "low",
                "--context-window",
                "4321",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 30
            while True:
                try:
                    if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if server.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError(
                        f"the bridge did not start: {server.stdout.read().decode()}"
                    )
                time.sleep(0.2)
            models = httpx.get(f"{base}/v1/models", timeout=5).json()
            response = httpx.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                json=_chat(ASKED),
                timeout=30,
            )
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=20)

        assert models["data"] == [
            {
                "id": "sonnet",
                "object": "model",
                "owned_by": "claude-code",
                "max_model_len": 4321,
            }
        ]
        assert (response.status_code, response.json()) == (
            200,
            _completion(recorded, "pong"),
        )
        (call,) = stand_in.events()[:1]
        assert call["argv"] == [
            *CLI_FLAGS,
            "--model",
            "sonnet",
            "--effort",
            "low",
            "--system-prompt-file",
            "<system>",
        ]
        assert (call["cwd_entries"], call["api_key"]) == ([], None)
        assert Path(call["cwd"]).name.startswith("teacher-bridge-")
        assert not Path(call["cwd"]).exists()
