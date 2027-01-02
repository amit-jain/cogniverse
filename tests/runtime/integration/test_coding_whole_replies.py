"""A coding request gets its whole program, or a failure that says why not.

Real route -> real ``AgentDispatcher`` -> real ``CodingAgent`` and
``SandboxManager`` over a loopback OpenShell gateway that runs the programs as
OS processes. The chat endpoint publishes its context window and, as a serving
engine does, ends a reply at the ``max_tokens`` the request asks for.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import dspy
import httpx
import pytest
from fastapi import FastAPI

from cogniverse_agents.coding_agent import (
    CLIENT_WORKSPACE,
    CODING_MAX_OUTPUT_TOKENS,
    MAX_INCOMPLETE_GENERATIONS,
    SANDBOX_PROGRAM,
    CodingAgent,
    CodingDeps,
    CodingInput,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.tenant_tiers import set_tenant_tier
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SemanticRouterConfig,
    SystemConfig,
)
from cogniverse_foundation.dspy import LenientJSONAdapter
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.routers import agents
from cogniverse_runtime.sandbox_manager import SandboxManager
from tests.utils.llm_endpoint_stub import serve_llm_endpoint, stub_token_count
from tests.utils.local_openshell import serve_local_gateway
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.ci_fast,
    pytest.mark.no_shared_vespa,
]

TENANTS = ("wholecode:alpha", "wholecode:beta")
CHAT_LIMIT = 1000
WINDOW = 16384
# Characters one stub token stands for when a reply is cut at its limit.
TOKEN_CHARS = 4
# No tenant here has a code index, so nothing is ever asked of a search store.
DEAD_PORT = 29071
TASK = "add up the numbered steps and print the total"
PLAN = "Add every step, then print the total."
CUT_FEEDBACK = (
    "The reply was cut off at its output limit before the program was complete. "
    "Write a shorter complete program."
)


ENGINE_STOPPED = (
    503,
    {"error": {"message": "engine stopped", "type": "server_error"}},
)


def program(steps: int) -> str:
    lines = ["total = 0", *(f"total += 1  # step {n:04d}" for n in range(steps))]
    return "\n".join([*lines, "print(total)"])


# Past the chat limit, within a coding reply's; and past both.
LONG_PROGRAM = program(300)
OVERLONG_PROGRAM = program(900)
SHORT_PROGRAM = program(3)


def prompt_of(body: dict) -> str:
    return "\n".join(str(message["content"]) for message in body["messages"])


def step_of(body: dict) -> str:
    prompt = prompt_of(body)
    if "is_successful" in prompt:
        return "evaluate"
    if "tool_args_json" in prompt:
        return "act"
    return "generate" if "file_name" in prompt else "plan"


def reply_with(generate, plan: str = PLAN):
    """Each step's reply, ended at the ``max_tokens`` its request asks for;
    ``generate(body)`` is the program."""

    def reply(body: dict) -> tuple[str, str]:
        step = step_of(body)
        if step == "plan":
            fields = {"reasoning": "Simple.", "plan": plan}
        elif step == "generate":
            fields = {
                "reasoning": "As planned.",
                "decisions": "Count from zero.",
                "code": generate(body),
                "file_name": "total.py",
            }
        elif step == "act":
            fields = {
                "reasoning": "Save the file.",
                "tool_name": "write_file",
                "tool_args_json": json.dumps({"text": generate(body)}),
                "summary": "",
            }
        else:
            fields = {"reasoning": "It ran.", "is_successful": True, "feedback": ""}
        if "response_format" in body:
            fields.pop("decisions", None)
            whole = json.dumps(fields)
        else:
            del fields["reasoning"]
            whole = "".join(
                f"[[ ## {name} ## ]]\n{value}\n\n" for name, value in fields.items()
            )
            whole += "[[ ## completed ## ]]"
        written = whole[: body["max_tokens"] * TOKEN_CHARS]
        return written, "stop" if written == whole else "length"

    return reply


@pytest.fixture
def gateway(tmp_path):
    (tmp_path / "sandboxes").mkdir()
    with serve_local_gateway(tmp_path / "sandboxes") as (served, endpoint):
        served.endpoint = endpoint
        yield served


@pytest.fixture
def telemetry_off(monkeypatch):
    from cogniverse_foundation.telemetry import manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import (
        TelemetryConfig,
        TelemetryManager,
    )

    monkeypatch.setattr(
        telemetry_manager_module,
        "_telemetry_manager",
        TelemetryManager(TelemetryConfig(enabled=False)),
    )


@pytest.fixture
def coding_route(gateway, tmp_path, monkeypatch, telemetry_off):
    """``coding_route(stub)``: a client of the agents route whose dispatcher
    sends its LM calls to ``stub``, through ``router`` for a pro tenant."""
    monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", gateway.endpoint)
    monkeypatch.setenv("OPENSHELL_CONFIG_DIR", str(tmp_path / "openshell-config"))
    sandboxes = SandboxManager(policy="required")
    assert sandboxes.available is True

    @contextmanager
    def bound(stub, router=None):
        config = json.loads(Path("configs/config.json").read_text())
        primary = {
            "model": "openai/stub-coder",
            "api_base": stub.api_base,
            "api_key": "not-required",
            "max_tokens": CHAT_LIMIT,
            "temperature": 0,
            "num_retries": 0,
            "request_timeout": 30,
        }
        config["llm_config"] = {"primary": primary}
        if router is not None:
            config["llm_config"]["pro"] = primary
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(config))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_file))
        manager = ConfigManager(store=InMemoryConfigStore())
        manager.set_system_config(
            SystemConfig(
                backend_url="http://localhost",
                backend_port=DEAD_PORT,
                semantic_router=SemanticRouterConfig(
                    enabled=router is not None,
                    semantic_router_url=router.api_base if router else "",
                ),
            )
        )
        if router is not None:
            set_tenant_tier(manager, TENANTS[0], "pro")
        registry = AgentRegistry(tenant_id=TENANTS[0], config_manager=manager)
        registry.register_agent(
            AgentEndpoint(
                name="coding_agent",
                url="http://127.0.0.1:8000",
                capabilities=["coding"],
            )
        )
        dispatcher = AgentDispatcher(
            agent_registry=registry,
            config_manager=manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            sandbox_manager=sandboxes,
        )
        monkeypatch.setattr(dispatcher, "_init_agent_memory", lambda *a, **k: None)
        monkeypatch.setattr(agents, "_dispatcher", dispatcher)
        app = FastAPI()
        app.include_router(agents.router, prefix="/agents")
        with dspy.context(adapter=LenientJSONAdapter()):
            yield httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://runtime",
                timeout=60,
            )

    BackendRegistry.get_instance().clear_instances()
    yield bound
    BackendRegistry.get_instance().clear_instances()
    sandboxes.close()


async def ask(client, tenant: str = TENANTS[0], task: str = TASK, **context):
    return await client.post(
        "/agents/coding_agent/process",
        json={
            "agent_name": "coding_agent",
            "query": task,
            "context": {"tenant_id": tenant, **context},
        },
    )


def chats(stub, step: str) -> list[dict]:
    return [
        body for body in stub.posted("/v1/chat/completions") if step_of(body) == step
    ]


def once_prepared(gateway, answer):
    """``answer``, given once the task's sandbox exists."""

    def held(body: dict):
        until = time.monotonic() + 5
        while gateway.created != ["sandbox-1"]:
            assert time.monotonic() < until, gateway.created
            time.sleep(0.02)
        return answer(body)

    return held


async def assert_nothing_ran_or_stayed(gateway) -> None:
    """The one sandbox prepared for the program was destroyed unused."""
    assert await asyncio.to_thread(gateway.destroyed_all) is True
    assert gateway.created == gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}
    assert gateway.execs == []


def assert_delivered(response, code: str, printed: str, plan: str = PLAN) -> None:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success", body
    result = body["result"]
    (path,) = result["files_modified"]
    assert os.path.basename(path) == "total.py"
    assert result["plan"] == plan
    assert result["code_changes"] == [
        {"file_path": path, "content": code, "change_type": "create"}
    ]
    assert result["execution_results"] == [
        {
            "stdout": printed,
            "stderr": "",
            "exit_code": 0,
            "command": f"python {path}",
            "success": True,
        }
    ]


async def test_a_program_longer_than_a_chat_reply_is_delivered_and_runs(
    coding_route, gateway
):
    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(lambda body: LONG_PROGRAM)
    )
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    assert_delivered(response, LONG_PROGRAM, "300\n")
    sent = stub.posted("/v1/chat/completions")
    assert [step_of(body) for body in sent] == ["plan", "generate", "evaluate"]
    assert [body["max_tokens"] for body in sent] == [CODING_MAX_OUTPUT_TOKENS] * 3
    assert ["reasoning" in prompt_of(body) for body in sent] == [False, False, True]
    assert SANDBOX_PROGRAM in prompt_of(sent[0])
    assert gateway.created == gateway.deleted == ["sandbox-1"]


async def test_a_file_written_through_a_client_tool_arrives_whole(
    coding_route, gateway
):
    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(lambda body: LONG_PROGRAM)
    )
    tool = {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to total.py.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }
    with coding_route(stub) as client:
        response = await ask(client, external_tools=[tool])
    stub.close()

    body = response.json()
    assert body["status"] == "input_required", body
    (call,) = body["pending_tool_calls"]
    assert call["name"] == "write_file"
    assert call["arguments"] == {"text": LONG_PROGRAM}
    sent = stub.posted("/v1/chat/completions")
    assert [step_of(body) for body in sent] == ["plan", "act"]
    assert [body["max_tokens"] for body in sent] == [CODING_MAX_OUTPUT_TOKENS] * 2
    assert CLIENT_WORKSPACE in prompt_of(sent[0])
    assert gateway.created == []


async def test_a_program_cut_twice_fails_with_the_plan_and_the_reason(
    coding_route, gateway
):
    stub = serve_llm_endpoint(
        context_window=WINDOW,
        reply=reply_with(once_prepared(gateway, lambda body: OVERLONG_PROGRAM)),
    )
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    body = response.json()
    error = f"Coding task failed after 2 iteration(s): {CUT_FEEDBACK}"
    assert MAX_INCOMPLETE_GENERATIONS == 2
    assert (body["status"], body["agent"], body["error"]) == (
        "error",
        "coding_agent",
        error,
    )
    result = body["result"]
    assert (result["plan"], result["error"], result["success"]) == (PLAN, error, False)
    assert (result["code_changes"], result["execution_results"]) == ([], [])
    assert len(chats(stub, "generate")) == 2
    await assert_nothing_ran_or_stayed(gateway)


async def test_a_cut_program_is_rewritten_shorter(coding_route, gateway):
    stub = serve_llm_endpoint(
        context_window=WINDOW,
        reply=reply_with(
            lambda body: (
                SHORT_PROGRAM if CUT_FEEDBACK in prompt_of(body) else OVERLONG_PROGRAM
            )
        ),
    )
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    assert_delivered(response, SHORT_PROGRAM, "3\n")
    assert response.json()["result"]["iterations_used"] == 2
    assert [CUT_FEEDBACK in prompt_of(b) for b in chats(stub, "generate")] == [
        False,
        True,
    ]


@pytest.mark.parametrize("recovers", [True, False], ids=["second-try", "never"])
async def test_a_program_without_a_file_name_is_asked_for_again(
    coding_route, gateway, recovers
):
    told = "The reply had no file_name."
    whole = reply_with(once_prepared(gateway, lambda body: SHORT_PROGRAM))

    def reply(body: dict) -> tuple[str, str]:
        written, ended = whole(body)
        if step_of(body) == "generate" and not (recovers and told in prompt_of(body)):
            written = written.replace("[[ ## file_name ## ]]\ntotal.py\n\n", "")
        return written, ended

    stub = serve_llm_endpoint(context_window=WINDOW, reply=reply)
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    assert len(chats(stub, "generate")) == MAX_INCOMPLETE_GENERATIONS
    if recovers:
        assert_delivered(response, SHORT_PROGRAM, "3\n")
        return
    body = response.json()
    assert (body["status"], body["error"], body["result"]["plan"]) == (
        "error",
        f"Coding task failed after 2 iteration(s): {told}",
        PLAN,
    )
    await assert_nothing_ran_or_stayed(gateway)


async def test_a_failed_program_is_corrected_not_rewritten_blind(coding_route, gateway):
    """The next attempt is shown the program that failed beside its error."""
    broken = SHORT_PROGRAM.replace("print(total)", "print(totals)")
    stub = serve_llm_endpoint(
        context_window=WINDOW,
        reply=reply_with(
            lambda body: SHORT_PROGRAM if broken in prompt_of(body) else broken
        ),
    )
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    result = response.json()["result"]
    assert (result["success"], result["iterations_used"]) == (True, 2)
    assert [run["exit_code"] for run in result["execution_results"]] == [1, 0]
    assert result["execution_results"][1]["stdout"] == "3\n"
    assert result["code_changes"][0]["content"] == SHORT_PROGRAM
    first, second = (prompt_of(body) for body in chats(stub, "generate"))
    assert "[[ ## previous_code ## ]]\nNone.\n" in first
    assert f"[[ ## previous_code ## ]]\n{broken}\n" in second
    assert "NameError: name 'totals' is not defined" in second


@pytest.mark.parametrize(
    "indexed, shown",
    [
        (
            [("lib/total.py", "total", "def total(rows):\n    return sum(rows)")],
            "# lib/total.py :: total\ndef total(rows):\n    return sum(rows)",
        ),
        ([], "No existing code context available."),
    ],
    ids=["indexed", "nothing indexed"],
)
async def test_the_check_reads_the_existing_code_the_writer_read(
    coding_route, gateway, monkeypatch, indexed, shown
):
    async def code_search(self, query, tenant_id):
        assert (query, tenant_id) == (TASK, TENANTS[0])
        return [
            {"metadata": {"file_path": path, "chunk_name": name, "source_code": code}}
            for path, name, code in indexed
        ]

    monkeypatch.setattr(AgentDispatcher, "_code_search", code_search)
    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(lambda body: SHORT_PROGRAM)
    )
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    assert response.json()["status"] == "success"

    def existing_code(step: str) -> list[str]:
        [body] = chats(stub, step)
        asked = str(body["messages"][-1]["content"])
        return re.findall(
            r"\[\[ ## code_context ## \]\]\n(.*?)\n\n\[\[ ## ", asked, re.DOTALL
        )

    assert existing_code("generate") == existing_code("evaluate") == [shown]
    assert gateway.live == {}


@pytest.mark.parametrize("prints_anew", [False, True], ids=["same", "different"])
async def test_a_rejected_program_that_prints_the_same_again_ends_the_task(
    coding_route, gateway, prints_anew
):
    """The writer read the check's objection and its program still prints what
    it did: asking again changes nothing. One that prints something else is a
    correction, and gets every attempt."""
    objection = "It should print 4."
    written: list = []

    def next_program(body: dict) -> str:
        written.append(prompt_of(body))
        return program(3 + len(written) * prints_anew) + f"  # try {len(written)}"

    whole = reply_with(next_program)

    def reply(body: dict) -> tuple[str, str]:
        text, ended = whole(body)
        if step_of(body) == "evaluate":
            text = json.dumps(
                {"reasoning": "No.", "is_successful": False, "feedback": objection}
            )
        return text, ended

    stub = serve_llm_endpoint(context_window=WINDOW, reply=reply)
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    tries = 5 if prints_anew else 2
    body = response.json()
    assert (body["status"], body["error"]) == (
        "error",
        f"Coding task failed after {tries} iteration(s): Exit code: 0\n"
        f"stderr: \nFeedback: {objection}",
    )
    result = body["result"]
    assert [run["stdout"] for run in result["execution_results"]] == [
        f"{3 + n * prints_anew}\n" for n in range(1, tries + 1)
    ]
    assert result["code_changes"][0]["content"].endswith(f"  # try {tries}")
    assert [objection in prompt for prompt in written] == [False] + [True] * (tries - 1)
    assert gateway.live == {}


async def test_a_cut_plan_fails_naming_the_request_and_the_cut(coding_route, gateway):
    """A step of a gateway request is dispatched without a request id: its
    failure names the task."""
    stub = serve_llm_endpoint(
        context_window=WINDOW,
        reply=reply_with(lambda body: SHORT_PROGRAM, plan="step " * 4000),
    )
    with coding_route(stub):
        named = [
            await agents._dispatcher.dispatch(
                "coding_agent", TASK, {"tenant_id": TENANTS[0], **context}
            )
            for context in ({}, {"request_id": "req-7"})
        ]
    stub.close()

    assert named == [
        {
            "status": "error",
            "agent": "coding_agent",
            "error": (
                f"Agent 'coding_agent' generation for request '{name}' produced no "
                "complete plan: the reply was cut off at its output limit"
            ),
        }
        for name in (TASK, "req-7")
    ]
    assert len(stub.posted("/v1/chat/completions")) == 2
    assert gateway.created == []


async def test_the_models_outage_is_reported_and_leaves_no_sandbox(
    coding_route, gateway
):
    stub = serve_llm_endpoint(
        context_window=WINDOW,
        reply=reply_with(lambda body: SHORT_PROGRAM),
        chat_error=lambda body: (
            once_prepared(gateway, lambda _: ENGINE_STOPPED)(body)
            if step_of(body) == "generate"
            else None
        ),
    )
    with coding_route(stub) as client:
        response = await ask(client, request_id="req-down")
    stub.close()

    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert (detail["error"], detail["agent"], detail["upstream_status"]) == (
        "llm_unavailable",
        "coding_agent",
        503,
    )
    assert detail["request_id"] == "req-down"
    await assert_nothing_ran_or_stayed(gateway)


async def test_two_requests_at_once_each_get_their_own_program_and_room(
    coding_route, gateway
):
    """Both generations are in flight together: one request caps its replies,
    the other does not, and neither takes the other's limit or program."""
    programs = {"alpha total": SHORT_PROGRAM, "beta total": LONG_PROGRAM}

    def generate(body: dict) -> str:
        (code,) = [c for name, c in programs.items() if name in prompt_of(body)]
        return code

    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(generate), hold_until=2
    )
    with coding_route(stub) as client:
        alpha, beta = await asyncio.gather(
            ask(client, TENANTS[0], "alpha total", max_output_tokens=700),
            ask(client, TENANTS[1], "beta total"),
        )
    stub.close()

    assert_delivered(alpha, SHORT_PROGRAM, "3\n")
    assert_delivered(beta, LONG_PROGRAM, "300\n")
    assert stub.max_in_flight == 2
    assert {
        name: {
            body["max_tokens"]
            for body in stub.posted("/v1/chat/completions")
            if name in prompt_of(body)
        }
        for name in programs
    } == {"alpha total": {700}, "beta total": {CODING_MAX_OUTPUT_TOKENS}}
    assert sorted(gateway.deleted) == ["sandbox-1", "sandbox-2"]


async def test_a_long_request_gets_the_room_its_prompt_leaves(coding_route):
    """The prompt is sent whole; the reply gets the rest of the window, and
    never less than the endpoint's own limit."""
    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(lambda body: SHORT_PROGRAM)
    )
    sizes = (13_000, 15_300)
    with coding_route(stub) as client:
        for size in sizes:
            response = await ask(client, task=" ".join(["word"] * size))
            assert_delivered(response, SHORT_PROGRAM, "3\n")
    stub.close()

    plans = chats(stub, "plan")
    used = [stub_token_count(body["messages"]) for body in plans]
    assert [prompt_of(body).count("word") for body in plans] == list(sizes)
    assert WINDOW - used[1] < CHAT_LIMIT < WINDOW - used[0] < CODING_MAX_OUTPUT_TOKENS
    assert [body["max_tokens"] for body in plans] == [WINDOW - used[0], CHAT_LIMIT]


async def test_an_unpublished_window_keeps_the_endpoints_limit(coding_route):
    stub = serve_llm_endpoint(reply=reply_with(lambda body: SHORT_PROGRAM))
    with coding_route(stub) as client:
        response = await ask(client)
    stub.close()

    assert_delivered(response, SHORT_PROGRAM, "3\n")
    assert [body["max_tokens"] for body in stub.posted("/v1/chat/completions")] == [
        CHAT_LIMIT
    ] * 3


async def test_a_pro_tenant_behind_the_router_gets_the_same_room(coding_route):
    """The routed LM reads the window of the endpoints serving it, not the
    router's."""
    served = serve_llm_endpoint(context_window=WINDOW)
    router = serve_llm_endpoint(reply=reply_with(lambda body: LONG_PROGRAM))
    with coding_route(served, router=router) as client:
        response = await ask(client)
    served.close()
    router.close()

    assert_delivered(response, LONG_PROGRAM, "300\n")
    assert [body["max_tokens"] for body in router.posted("/v1/chat/completions")] == [
        CODING_MAX_OUTPUT_TOKENS
    ] * 3
    assert served.posted("/v1/chat/completions") == []


async def test_the_plan_and_the_program_stream_as_they_are_written(
    gateway, coding_route
):
    stub = serve_llm_endpoint(
        context_window=WINDOW, reply=reply_with(lambda body: SHORT_PROGRAM)
    )
    manager = SandboxManager(policy="required")
    agent = CodingAgent(
        CodingDeps(tenant_id=TENANTS[0]),
        sandbox_manager=manager,
        config_manager=ConfigManager(store=InMemoryConfigStore()),
    )
    lm = create_dspy_lm(
        LLMEndpointConfig(
            model="openai/stub-coder", api_base=stub.api_base, api_key="none"
        )
    )
    try:
        with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
            events = [
                event
                async for event in await agent.process(
                    CodingInput(task=TASK, tenant_id=TENANTS[0]), stream=True
                )
            ]
    finally:
        manager.close()
        stub.close()

    assert events[-1]["type"] == "final", events[-1]
    assert events[-1]["data"]["code_changes"][0]["content"] == SHORT_PROGRAM
    texts = {"plan": [], "code": []}
    for event in events:
        if event.get("phase") == "token" and event["data"]["output_field"] in texts:
            texts[event["data"]["output_field"]].append(event["data"]["accumulated"])
    for field, whole in (("plan", PLAN), ("code", SHORT_PROGRAM)):
        assert texts[field][-1] == whole
        assert texts[field][0] == whole[: len(texts[field][0])] != whole
