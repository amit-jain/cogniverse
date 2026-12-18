"""An OpenAI-compatible chat endpoint answered by the Claude Code CLI signed in
on this host.

A training job that names this endpoint as its teacher has each chat request
answered by one ``claude -p`` call: no tools, no user or project
customisation, no stored session. The CLI's own sign-in pays for the call, so
the endpoint serves the person signed in on this host and nobody else.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# What every call passes besides the model, the effort, the system prompt and
# the reply schema: nothing but the model's own answer comes back.
CLI_FLAGS = (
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
NO_SYSTEM_MESSAGE = "You are a helpful assistant."
TRANSCRIPT_HEAD = "The conversation so far, oldest first:"
TRANSCRIPT_TAIL = "Reply to this next message:"
# A token covers at least one byte, so bytes bound tokens from above; each
# message adds its role and separators.
TOKENS_PER_MESSAGE = 8
# The key that would take over from the CLI's sign-in in print mode.
API_KEY_ENV = "ANTHROPIC_API_KEY"


@dataclass(frozen=True)
class BridgeSettings:
    """``model`` is what the CLI is asked for and the one id ``/v1/models``
    reports; ``work_dir`` is the empty directory each call runs in and ``env``
    the CLI's whole environment."""

    cli: str
    model: str
    effort: str
    token: str
    work_dir: Path
    env: Mapping[str, str]
    context_window: int = 200_000
    max_concurrent: int = 2
    daily_calls: int = 500
    call_timeout_s: float = 180.0


class BridgeRequestError(ValueError):
    """The chat request asks for something the CLI cannot do."""


class CliFailure(RuntimeError):
    """The CLI did not return an answer. ``api_status`` is the HTTP status
    the model API answered the CLI with and ``reason`` the CLI's own name
    for the failure, when it reported them."""

    def __init__(
        self,
        message: str,
        api_status: Optional[int] = None,
        reason: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.api_status = api_status
        self.reason = reason


class CliTimeout(CliFailure):
    """The CLI was still running at the call's deadline and was killed."""


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" for part in content
    ):
        return "".join(str(part.get("text", "")) for part in content)
    raise BridgeRequestError("only text message content is supported")


def system_and_prompt(messages: Any) -> tuple[str, str]:
    """The CLI's system prompt and its one prompt for a chat's ``messages``.

    System messages join into the system prompt. A single user message is the
    prompt as written; earlier turns are written out above the last one.
    """
    if not isinstance(messages, list) or not messages:
        raise BridgeRequestError("messages must be a non-empty list")
    system, turns = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise BridgeRequestError("each message must be an object")
        role, content = message.get("role"), _text(message.get("content"))
        if role == "system":
            system.append(content)
        elif role in ("user", "assistant"):
            turns.append((role, content))
        else:
            raise BridgeRequestError(f"unsupported message role {role!r}")
    if not turns or turns[-1][0] != "user":
        raise BridgeRequestError("the last message must be a user message")
    last = turns[-1][1]
    if len(turns) == 1:
        prompt = last
    else:
        earlier = "\n\n".join(f"[{role}]\n{content}" for role, content in turns[:-1])
        prompt = f"{TRANSCRIPT_HEAD}\n\n{earlier}\n\n{TRANSCRIPT_TAIL}\n\n{last}"
    return "\n\n".join(system) or NO_SYSTEM_MESSAGE, prompt


def reply_schema(response_format: Any) -> Optional[dict]:
    """The JSON schema the reply must satisfy, or None for a free-text reply."""
    if response_format is None:
        return None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "text":
        return None
    if kind == "json_object":
        return {"type": "object"}
    if kind == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema")
        if isinstance(schema, dict):
            return schema
    raise BridgeRequestError(f"unsupported response_format {response_format!r}")


def token_upper_bound(messages: Any) -> int:
    """A count no tokenizer exceeds for ``messages``: their bytes plus
    ``TOKENS_PER_MESSAGE`` each."""
    if not isinstance(messages, list):
        raise BridgeRequestError("messages must be a list")
    return sum(
        len(_text(message.get("content")).encode()) + TOKENS_PER_MESSAGE
        for message in messages
        if isinstance(message, dict)
    )


async def ask_cli(
    settings: BridgeSettings, system: str, prompt: str, schema: Optional[dict]
) -> dict:
    """One ``claude -p`` call; returns the CLI's result object.

    Raises:
        CliTimeout: the CLI ran past ``call_timeout_s`` and was killed.
        CliFailure: the CLI could not be started, printed no result object or
            reported an error.
    """
    with tempfile.TemporaryDirectory() as scratch:
        system_file = Path(scratch) / "system.txt"
        await asyncio.to_thread(system_file.write_text, system, "utf-8")
        argv = [
            settings.cli,
            *CLI_FLAGS,
            "--model",
            settings.model,
            "--effort",
            settings.effort,
            "--system-prompt-file",
            str(system_file),
        ]
        if schema is not None:
            argv += ["--json-schema", json.dumps(schema)]
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=settings.work_dir,
                env=dict(settings.env),
                start_new_session=True,
            )
        except OSError as exc:
            raise CliFailure(f"{settings.cli} could not be started: {exc}") from exc
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(prompt.encode()), settings.call_timeout_s
            )
        except asyncio.TimeoutError as exc:
            raise CliTimeout(
                f"{settings.cli} gave no answer within {settings.call_timeout_s:g} s"
            ) from exc
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
    try:
        result = json.loads(stdout)
    except ValueError:
        result = None
    if not isinstance(result, dict) or result.get("type") != "result":
        raise CliFailure(
            f"{settings.cli} exited {process.returncode} without a result: "
            f"{stderr.decode(errors='replace').strip()[-500:]}"
        )
    if result.get("is_error") or process.returncode != 0:
        status = result.get("api_error_status")
        reason = result.get("api_error") or result.get("api_error_type")
        raise CliFailure(
            str(result.get("result") or f"exit {process.returncode}"),
            status if isinstance(status, int) else None,
            reason if isinstance(reason, str) else None,
        )
    return result


def _error(
    status: int, kind: str, message: str, reason: Optional[str] = None
) -> JSONResponse:
    error = {"message": message, "type": kind, "code": status}
    if reason is not None:
        error["reason"] = reason
    return JSONResponse({"error": error}, status_code=status)


def _reply_content(result: dict, schema: Optional[dict]) -> str:
    if schema is None:
        answer = result.get("result")
        if not isinstance(answer, str):
            raise CliFailure("the CLI's result carries no text")
        return answer
    structured = result.get("structured_output")
    if not isinstance(structured, dict):
        raise CliFailure("the CLI's result carries no structured output")
    return json.dumps(structured)


def build_app(
    settings: BridgeSettings,
    today: Callable[[], date] = lambda: datetime.now(timezone.utc).date(),
) -> FastAPI:
    """The bridge's HTTP app.

    ``/health``, ``/v1/models`` and ``/tokenize`` cost nothing and need no
    token. ``/v1/chat/completions`` needs ``settings.token`` as the bearer,
    runs at most ``max_concurrent`` CLI calls at once and starts at most
    ``daily_calls`` per UTC day of this process.
    """
    app = FastAPI()
    slots = asyncio.Semaphore(settings.max_concurrent)
    started = {"day": today(), "calls": 0}

    def admit() -> bool:
        day = today()
        if day != started["day"]:
            started.update(day=day, calls=0)
        if started["calls"] >= settings.daily_calls:
            return False
        started["calls"] += 1
        return True

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.model,
                    "object": "model",
                    "owned_by": "claude-code",
                    "max_model_len": settings.context_window,
                }
            ],
        }

    @app.post("/tokenize")
    async def tokenize(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return _error(
                400, "invalid_request_error", "the body must be a JSON object"
            )
        try:
            count = token_upper_bound(body.get("messages"))
        except BridgeRequestError as exc:
            return _error(400, "invalid_request_error", str(exc))
        return JSONResponse({"count": count, "max_model_len": settings.context_window})

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        if request.headers.get("authorization") != f"Bearer {settings.token}":
            return _error(
                401, "authentication_error", "a valid bearer token is required"
            )
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return _error(
                400, "invalid_request_error", "the body must be a JSON object"
            )
        if body.get("model") != settings.model:
            return _error(
                404,
                "model_not_found",
                f"this endpoint serves {settings.model!r}, not {body.get('model')!r}",
            )
        try:
            if body.get("stream"):
                raise BridgeRequestError("streaming is not supported")
            if body.get("n", 1) != 1:
                raise BridgeRequestError("only one choice per request is supported")
            system, prompt = system_and_prompt(body.get("messages"))
            schema = reply_schema(body.get("response_format"))
        except BridgeRequestError as exc:
            return _error(400, "invalid_request_error", str(exc))
        if not admit():
            return _error(
                429,
                "call_cap_reached",
                f"this endpoint has started its {settings.daily_calls} calls for "
                f"{started['day'].isoformat()} (UTC)",
            )
        try:
            async with slots:
                result = await ask_cli(settings, system, prompt, schema)
            content = _reply_content(result, schema)
        except CliTimeout as exc:
            return _error(504, "claude_cli_timeout", str(exc))
        except CliFailure as exc:
            return _error(
                429 if exc.api_status == 429 else 502,
                "claude_cli_error",
                str(exc),
                exc.reason,
            )
        usage = result.get("usage") or {}
        prompt_tokens = sum(
            int(usage.get(name) or 0)
            for name in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        )
        completion_tokens = int(usage.get("output_tokens") or 0)
        return JSONResponse(
            {
                "id": f"chatcmpl-{result.get('session_id', '')}",
                "object": "chat.completion",
                "model": settings.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )

    return app
