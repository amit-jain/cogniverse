"""A coding task owns one sandbox from its first write to its cleanup.

Real ``SandboxManager``, ``SandboxSessionPool``, ``CodingAgent`` and the
shipped ``openshell`` SDK, driven over real gRPC against a gateway this
module serves on loopback. Each sandbox is a separate directory and every
command is a real OS process, so file and process visibility across
sessions is observed rather than asserted about a double.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dspy
import grpc
import pytest

from cogniverse_agents.coding_agent import (
    CodeGenerationSignature,
    CodingAgent,
    CodingDeps,
    CodingInput,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_runtime.openshell_health import GatewayHealthProbe
from cogniverse_runtime.sandbox_manager import SandboxManager
from cogniverse_runtime.sandbox_pool import SandboxSessionPool
from tests.utils.local_openshell import serve_local_gateway

pytestmark = pytest.mark.integration

FAILING_CODE = "import sys\nprint('controlled failure', file=sys.stderr)\nsys.exit(7)"


def _config_manager() -> ConfigManager:
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _reply(prompt: str, fields: dict) -> str:
    """``fields`` in the form the prompt asks for: marked plain text, else JSON."""
    if "[[ ## completed ## ]]" not in prompt:
        return json.dumps(fields)
    return (
        "".join(
            f"[[ ## {name} ## ]]\n{value}\n\n"
            for name, value in fields.items()
            if name != "reasoning"
        )
        + "[[ ## completed ## ]]"
    )


class _LMHandler(BaseHTTPRequestHandler):
    """Chat-completions endpoint with fixed answers for each DSPy signature.

    Code generation answers per task: ``Run the program.`` gets the failing
    program as ``failing.py``; ``Print N, save it as NAME`` gets
    ``print(N)`` named NAME after every concurrent generation has arrived.
    """

    generation_barrier: threading.Barrier | None = None
    while_generating = None

    def log_message(self, *_args):
        return

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = json.dumps(body["messages"])
        named = re.search(r"Print (\d+), save it as (\S+?)\.(?:\\n| |\")", prompt)
        if "file_name" in prompt and "is_successful" not in prompt:
            if self.while_generating is not None:
                self.while_generating()
        if "is_successful" in prompt:
            if named:
                output = {
                    "reasoning": "It printed the number.",
                    "is_successful": True,
                    "feedback": "",
                }
            else:
                output = {
                    "reasoning": "Nonzero exit.",
                    "is_successful": False,
                    "feedback": "Exit 7 is a failure.",
                }
        elif "file_name" in prompt and named:
            if self.generation_barrier is not None:
                self.generation_barrier.wait()
            output = {
                "decisions": "The task names the file.",
                "code": f"print({named.group(1)})",
                "file_name": named.group(2),
            }
        elif "file_name" in prompt:
            output = {
                "decisions": "Emit the requested failure.",
                "code": FAILING_CODE,
                "file_name": "failing.py",
            }
        else:
            output = {"reasoning": "Run it.", "plan": "Run the given program."}
        data = json.dumps(
            {
                "id": "local",
                "object": "chat.completion",
                "created": 1,
                "model": "local-coding-fixture",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": _reply(prompt, output),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def gateway(tmp_path):
    with serve_local_gateway(tmp_path / "sandboxes") as (served, endpoint):
        (tmp_path / "sandboxes").mkdir(exist_ok=True)
        served.endpoint = endpoint
        yield served


@pytest.fixture
def sandbox_manager(gateway, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", gateway.endpoint)
    monkeypatch.setenv("OPENSHELL_CONFIG_DIR", str(tmp_path / "openshell-config"))
    manager = SandboxManager(policy="required")
    assert manager.available is True
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture
def coding_lm():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LMHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield dspy.LM(
            "openai/local-coding-fixture",
            api_base=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="local",
            cache=False,
            num_retries=0,
            timeout=20,
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def _agent(manager, tenant: str) -> CodingAgent:
    return CodingAgent(
        CodingDeps(tenant_id=tenant),
        sandbox_manager=manager,
        config_manager=_config_manager(),
    )


@pytest.mark.asyncio
async def test_concurrent_tasks_run_the_file_they_wrote(sandbox_manager, gateway):
    """Two tasks interleaved between write and run keep their own sandbox."""
    after_write = asyncio.Barrier(2)
    names: list[str] = []

    async def run(tenant: str, value: int) -> dict:
        agent = _agent(sandbox_manager, tenant)
        async with sandbox_manager.task_session("coding_agent", tenant) as session:
            names.append(session.session_name)
            direct_exec = session.exec

            async def interleaved(command, timeout_seconds):
                result = await direct_exec(command, timeout_seconds)
                if timeout_seconds == 30:
                    await after_write.wait()
                return result

            session.exec = interleaved
            result = await agent._execute_in_sandbox(
                "/tmp/coding_shared/solution.py",
                f"print({value})",
                "python",
                session,
            )
            session.exec = direct_exec
            read_back = await session.exec(
                ["sh", "-c", "cat /tmp/coding_shared/solution.py"], 10
            )
            assert read_back == {
                "stdout": f"print({value})\n",
                "stderr": "",
                "exit_code": 0,
            }
            return result

    first, second = await asyncio.gather(
        run("prodfixagents:alpha", 11), run("prodfixagents:beta", 22)
    )
    assert first == {
        "stdout": "11\n",
        "stderr": "",
        "exit_code": 0,
        "command": "python /tmp/coding_shared/solution.py",
        "success": True,
    }
    assert second["stdout"] == "22\n"
    assert second["exit_code"] == 0
    assert sorted(names) == ["sandbox-1", "sandbox-2"]
    assert sorted(gateway.deleted) == ["sandbox-1", "sandbox-2"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_next_task_cannot_see_prior_task_files(sandbox_manager, gateway):
    """Each task gets an empty filesystem."""
    names: list[str] = []
    for tenant in [
        "prodfixagents:alpha",
        "prodfixagents:alpha",
        "prodfixagents:beta",
    ]:
        async with sandbox_manager.task_session("coding_agent", tenant) as session:
            names.append(session.session_name)
            probe = await session.exec(
                [
                    "sh",
                    "-c",
                    "test ! -e /tmp/task-secret "
                    "&& printf secret > /tmp/task-secret "
                    "&& echo fresh",
                ],
                10,
            )
            assert probe == {"stdout": "fresh\n", "stderr": "", "exit_code": 0}
            listing = await session.exec(["sh", "-c", "ls /tmp"], 10)
            assert listing == {
                "stdout": "task-secret\n",
                "stderr": "",
                "exit_code": 0,
            }
    assert names == ["sandbox-1", "sandbox-2", "sandbox-3"]
    assert gateway.deleted == ["sandbox-1", "sandbox-2", "sandbox-3"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_write_failure_stops_the_run(sandbox_manager, gateway):
    """A write that cannot land never executes a stale or absent file."""
    agent = _agent(sandbox_manager, "prodfixagents:write")
    async with sandbox_manager.task_session(
        "coding_agent", "prodfixagents:write"
    ) as session:
        seeded = await session.exec(
            [
                "sh",
                "-c",
                "mkdir -p /tmp/coding_blocked "
                "&& printf \"print('stale')\" > /tmp/coding_blocked/solution.py "
                "&& chmod 400 /tmp/coding_blocked/solution.py",
            ],
            10,
        )
        assert seeded["exit_code"] == 0
        before = len(gateway.execs)
        result = await agent._execute_in_sandbox(
            "/tmp/coding_blocked/solution.py",
            "print('must not run')",
            "python",
            session,
        )
        assert result["success"] is False
        assert result["exit_code"] == 2
        assert result["stdout"] == ""
        assert result["stderr"].endswith("Permission denied\n")
        assert len(gateway.execs) - before == 1
        unchanged = await session.exec(
            ["sh", "-c", "cat /tmp/coding_blocked/solution.py"], 10
        )
        assert unchanged["stdout"] == "print('stale')"


@pytest.mark.asyncio
async def test_readiness_failure_deletes_the_sandbox_it_created(gateway):
    """A sandbox whose readiness check fails is deleted, not orphaned."""
    from openshell import SandboxClient

    client = SandboxClient(endpoint=gateway.endpoint, timeout=5)
    try:
        failing = SandboxSessionPool(client)
        gateway.readiness_error = grpc.StatusCode.UNAVAILABLE
        for _ in range(3):
            with pytest.raises(grpc.RpcError) as raised:
                with failing.task_session():
                    pytest.fail("session yielded")
            assert raised.value.code() is grpc.StatusCode.UNAVAILABLE
        assert gateway.created == ["sandbox-1", "sandbox-2", "sandbox-3"]
        assert gateway.deleted == ["sandbox-1", "sandbox-2", "sandbox-3"]
        assert gateway.live == {}
        assert failing.stats() == {"max_pool_size": 8, "task_sessions": 0}

        gateway.readiness_error = None
        recovered = SandboxSessionPool(client)
        with recovered.task_session() as session:
            result = session.exec(["echo", "recovered"], timeout_seconds=5)
        assert (result.exit_code, result.stdout, result.stderr) == (
            0,
            "recovered\n",
            "",
        )
        recovered.close_all()
        failing.close_all()
        assert gateway.live == {}
    finally:
        client.close()


@pytest.mark.asyncio
async def test_gateway_exec_outage_still_destroys_the_task_sandbox(
    sandbox_manager, gateway
):
    """A boundary failure mid-task raises and leaves no sandbox behind."""
    with pytest.raises(grpc.RpcError) as raised:
        async with sandbox_manager.task_session(
            "coding_agent", "prodfixagents:fault"
        ) as session:
            gateway.exec_error = grpc.StatusCode.UNAVAILABLE
            await session.exec(["echo", "hi"], 5)
    assert raised.value.code() is grpc.StatusCode.UNAVAILABLE
    assert gateway.created == ["sandbox-1"]
    assert gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_failing_coding_task_reports_failure_not_completion(
    sandbox_manager, gateway, coding_lm
):
    """A task whose program exits nonzero is reported as a failure."""
    agent = _agent(sandbox_manager, "prodfixagents:code")
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        output = await agent.process(
            CodingInput(
                task="Run the program.",
                tenant_id="prodfixagents:code",
                max_iterations=2,
            )
        )
    assert output.success is False
    assert output.iterations_used == 2
    assert [
        (r["exit_code"], r["stdout"], r["stderr"]) for r in output.execution_results
    ] == [(7, "", "controlled failure\n")] * 2
    assert output.error == (
        "Coding task failed after 2 iteration(s): Exit code: 7\n"
        "stderr: controlled failure\n\n"
        "Feedback: Exit 7 is a failure."
    )
    assert output.summary == output.error
    (written,) = output.files_modified
    assert os.path.basename(written) == "failing.py"
    assert os.path.basename(os.path.dirname(written)).startswith("coding_")
    assert [r["command"] for r in output.execution_results] == [f"python {written}"] * 2
    assert gateway.created == ["sandbox-1"]
    assert gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}


@pytest.fixture
def while_generating():
    """Sets what the LM endpoint does before it answers a generation call."""

    def set_to(action):
        _LMHandler.while_generating = staticmethod(action)

    try:
        yield set_to
    finally:
        _LMHandler.while_generating = None


def _within(seconds: float, holds) -> bool:
    until = time.monotonic() + seconds
    while not holds():
        if time.monotonic() > until:
            return False
        time.sleep(0.02)
    return True


def _printing(tenant: str) -> CodingInput:
    return CodingInput(
        task="Print 11, save it as eleven.py.", tenant_id=tenant, max_iterations=1
    )


@pytest.mark.asyncio
async def test_the_sandbox_is_prepared_while_the_program_is_written(
    sandbox_manager, gateway, coding_lm, while_generating
):
    """The generation call is answered only once the sandbox exists."""
    seen: list[bool] = []
    while_generating(
        lambda: seen.append(_within(5, lambda: gateway.created == ["sandbox-1"]))
    )
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        output = await _agent(sandbox_manager, "prodfixagents:early").process(
            _printing("prodfixagents:early")
        )
    assert seen == [True]
    assert output.success is True
    assert [(r["exit_code"], r["stdout"]) for r in output.execution_results] == [
        (0, "11\n")
    ]
    assert gateway.created == gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_a_task_cancelled_while_generating_leaves_no_sandbox(
    sandbox_manager, gateway, coding_lm, while_generating
):
    generating, answer = threading.Event(), threading.Event()

    def held():
        generating.set()
        answer.wait(10)

    while_generating(held)
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        task = asyncio.create_task(
            _agent(sandbox_manager, "prodfixagents:cancel").process(
                _printing("prodfixagents:cancel")
            )
        )
        assert await asyncio.to_thread(generating.wait, 10)
        assert await asyncio.to_thread(
            _within, 5, lambda: gateway.created == ["sandbox-1"]
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        answer.set()
    assert await asyncio.to_thread(_within, 5, lambda: gateway.deleted == ["sandbox-1"])
    assert gateway.created == ["sandbox-1"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_a_cold_sandbox_does_not_hold_a_task_past_its_time_limit(
    sandbox_manager, gateway, coding_lm
):
    gateway.image_pulled.clear()
    started = time.monotonic()
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                _agent(sandbox_manager, "prodfixagents:cold").process(
                    _printing("prodfixagents:cold")
                ),
                timeout=2,
            )
    assert 2 <= time.monotonic() - started < 3
    assert (gateway.created, gateway.deleted) == (["sandbox-1"], [])
    gateway.image_pulled.set()
    assert await asyncio.to_thread(_within, 5, lambda: gateway.deleted == ["sandbox-1"])
    assert gateway.live == {}
    assert sandbox_manager._pool.stats() == {"max_pool_size": 8, "task_sessions": 0}


@pytest.mark.asyncio
async def test_the_gateway_s_first_sandbox_is_opened_before_any_task(
    sandbox_manager, gateway
):
    probe = GatewayHealthProbe(sandbox_manager=sandbox_manager, interval_seconds=0.05)
    gateway.image_pulled.clear()
    probe.start()
    try:
        assert await asyncio.to_thread(
            _within, 5, lambda: gateway.created == ["sandbox-1"]
        )
        gateway.image_pulled.set()
        assert await asyncio.to_thread(
            _within, 5, lambda: gateway.deleted == ["sandbox-1"]
        )
        await asyncio.sleep(0.3)
    finally:
        await probe.stop()
    assert gateway.created == ["sandbox-1"]
    assert gateway.live == {}
    assert gateway.execs == []


@pytest.mark.asyncio
async def test_a_task_that_writes_no_program_leaves_no_sandbox(
    sandbox_manager, gateway, monkeypatch
):
    from cogniverse_foundation.dspy import LMReplyCutOff

    agent = _agent(sandbox_manager, "prodfixagents:cut")

    async def planned(*_args):
        return "Print it."

    async def cut_off(*_args, on_output=None):
        assert await asyncio.to_thread(
            _within, 5, lambda: gateway.created == ["sandbox-1"]
        )
        raise LMReplyCutOff(
            adapter_name="TextFieldsAdapter",
            signature=CodeGenerationSignature,
            lm_response="[[ ## code ## ]]\nprint(",
            missing_fields=["code"],
            parsed_result={},
        )

    monkeypatch.setattr(agent, "_plan", planned)
    monkeypatch.setattr(agent, "_generate_code", cut_off)
    output = await agent.process(_printing("prodfixagents:cut"))
    assert (output.success, output.execution_results) == (False, [])
    assert await asyncio.to_thread(gateway.destroyed_all) is True
    assert gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("outage_ends", [True, False])
async def test_a_sandbox_that_could_not_be_prepared_is_asked_for_again_when_needed(
    sandbox_manager, gateway, coding_lm, while_generating, outage_ends
):
    """An outage while the program was written costs the task nothing once it
    is over; one that lasts fails the task with the gateway's error."""
    gateway.readiness_error = grpc.StatusCode.UNAVAILABLE
    seen: list[bool] = []

    def program_written():
        seen.append(_within(5, lambda: gateway.deleted == ["sandbox-1"]))
        if outage_ends:
            gateway.readiness_error = None

    while_generating(program_written)
    agent = _agent(sandbox_manager, "prodfixagents:outage")
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        if outage_ends:
            output = await agent.process(_printing("prodfixagents:outage"))
            assert output.success is True
            assert output.execution_results[0]["stdout"] == "11\n"
        else:
            with pytest.raises(grpc.RpcError) as raised:
                await agent.process(_printing("prodfixagents:outage"))
            assert raised.value.code() is grpc.StatusCode.UNAVAILABLE
    assert seen == [True]
    assert gateway.created == gateway.deleted == ["sandbox-1", "sandbox-2"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_a_sandbox_that_fails_while_the_program_waits_is_asked_for_again(
    sandbox_manager, gateway, coding_lm
):
    gateway.readiness_error = grpc.StatusCode.UNAVAILABLE
    gateway.answers_after_s = 2.0

    def outage_ends_with_the_first_sandbox():
        ended = _within(15, lambda: gateway.deleted == ["sandbox-1"])
        gateway.readiness_error, gateway.answers_after_s = None, 0.0
        return ended

    outage = asyncio.create_task(asyncio.to_thread(outage_ends_with_the_first_sandbox))
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        output = await _agent(sandbox_manager, "prodfixagents:waits").process(
            _printing("prodfixagents:waits")
        )
    assert await outage is True
    assert (output.success, output.error) == (True, None)
    assert [run["stdout"] for run in output.execution_results] == ["11\n"]
    assert gateway.created == gateway.deleted == ["sandbox-1", "sandbox-2"]
    assert gateway.live == {}


@pytest.fixture
def generation_barrier():
    _LMHandler.generation_barrier = threading.Barrier(2, timeout=30)
    try:
        yield _LMHandler.generation_barrier
    finally:
        _LMHandler.generation_barrier = None


@pytest.mark.asyncio
async def test_concurrent_tasks_each_write_and_run_their_named_file(
    sandbox_manager, gateway, coding_lm, generation_barrier
):
    """Two tasks generating at once each write and run the file their own
    task names."""

    async def run(tenant: str, value: int, name: str):
        agent = _agent(sandbox_manager, tenant)
        with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
            return await agent.process(
                CodingInput(
                    task=f"Print {value}, save it as {name}.",
                    tenant_id=tenant,
                    max_iterations=1,
                )
            )

    first, second = await asyncio.gather(
        run("prodfixagents:alpha", 11, "alpha_eleven.py"),
        run("prodfixagents:beta", 22, "beta_twenty_two.py"),
    )

    for output, value, name in (
        (first, 11, "alpha_eleven.py"),
        (second, 22, "beta_twenty_two.py"),
    ):
        (written,) = output.files_modified
        assert os.path.basename(written) == name
        assert output.code_changes == [
            {
                "file_path": written,
                "content": f"print({value})",
                "change_type": "create",
            }
        ]
        assert output.execution_results == [
            {
                "stdout": f"{value}\n",
                "stderr": "",
                "exit_code": 0,
                "command": f"python {written}",
                "success": True,
            }
        ]
        assert (output.success, output.error) == (True, None)
    assert generation_barrier.n_waiting == 0
    assert sorted(gateway.deleted) == ["sandbox-1", "sandbox-2"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_unsafe_file_name_is_regenerated_and_never_written(
    sandbox_manager, gateway, coding_lm, while_generating
):
    """A generated file name with directory parts fails its iteration with the
    reason, and nothing is written or run in the sandbox prepared for it."""
    while_generating(lambda: _within(5, lambda: gateway.created == ["sandbox-1"]))
    agent = _agent(sandbox_manager, "prodfixagents:escape")
    with dspy.context(lm=coding_lm, adapter=dspy.JSONAdapter()):
        output = await agent.process(
            CodingInput(
                task="Print 5, save it as ../escape.py.",
                tenant_id="prodfixagents:escape",
                max_iterations=2,
            )
        )

    assert output.success is False
    assert output.iterations_used == 2
    assert output.error == (
        "Coding task failed after 2 iteration(s): Invalid file_name: "
        "file name '../escape.py' has directory parts"
    )
    assert (output.code_changes, output.files_modified, output.execution_results) == (
        [],
        [],
        [],
    )
    assert await asyncio.to_thread(gateway.destroyed_all) is True
    assert gateway.created == gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}
    assert gateway.execs == []


@pytest.mark.asyncio
async def test_concurrent_tasks_do_not_exceed_the_sandbox_cap(
    gateway, tmp_path, monkeypatch
):
    """Container creation is bounded by the pool cap, not by request load."""
    from cogniverse_runtime.sandbox_pool import SandboxCapacityError

    monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", gateway.endpoint)
    monkeypatch.setenv("OPENSHELL_CONFIG_DIR", str(tmp_path / "openshell-config"))
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POOL_SIZE", "3")
    manager = SandboxManager(policy="required")
    assert manager.available is True
    attempted = asyncio.Barrier(12)
    live = {"now": 0, "peak": 0}

    async def task(index: int) -> str:
        try:
            async with manager.task_session("coding_agent", f"prodfixagents:t{index}"):
                live["now"] += 1
                live["peak"] = max(live["peak"], live["now"])
                # No lease is released before every task has attempted, so a
                # refusal cannot be an artefact of fast turnover.
                await attempted.wait()
                live["now"] -= 1
                return "leased"
        except SandboxCapacityError as exc:
            assert str(exc) == "Sandbox task capacity reached: 3 sessions in use"
            await attempted.wait()
            return "refused"

    try:
        outcomes = await asyncio.gather(*[task(i) for i in range(12)])
    finally:
        manager.close()

    assert sorted(outcomes) == ["leased"] * 3 + ["refused"] * 9
    assert live["peak"] == 3
    assert gateway.created == ["sandbox-1", "sandbox-2", "sandbox-3"]
    assert sorted(gateway.deleted) == ["sandbox-1", "sandbox-2", "sandbox-3"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_runtime_shutdown_deletes_the_live_task_sandbox(sandbox_manager, gateway):
    """Shutdown during a task reclaims its container instead of orphaning it."""
    async with sandbox_manager.task_session("coding_agent", "prodfixagents:shut"):
        await asyncio.to_thread(sandbox_manager.close)
        assert gateway.deleted == ["sandbox-1"]
        assert gateway.live == {}
    assert gateway.created == ["sandbox-1"]
    assert gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}


@pytest.mark.asyncio
async def test_gateway_reconnect_deletes_the_live_task_sandbox(
    sandbox_manager, gateway
):
    """A cert-rotation reconnect reclaims the task's container on the old client."""
    async with sandbox_manager.task_session("coding_agent", "prodfixagents:rotate"):
        assert await asyncio.to_thread(sandbox_manager.reconnect) is True
        assert gateway.deleted == ["sandbox-1"]
        assert gateway.live == {}
    assert gateway.created == ["sandbox-1"]
    assert gateway.deleted == ["sandbox-1"]
    assert gateway.live == {}
