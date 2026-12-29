"""CodingAgent must remove its temp workspace after a run.

The workspace is only a staging area for the file write (the sandbox is the
real execution environment). It was created per request with mkdtemp and never
removed, so the pod's disk grew unbounded under load.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from cogniverse_agents.coding_agent import (
    CodeContext,
    CodingAgent,
    CodingDeps,
    CodingInput,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The injected ConfigManager the agent constructor requires."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


@pytest.mark.asyncio
async def test_workspace_removed_after_run():
    from contextlib import asynccontextmanager

    class Manager:
        @asynccontextmanager
        async def task_session(self, agent_type, tenant_id):
            yield object()

    agent = CodingAgent(
        CodingDeps(tenant_id="acme:acme"),
        sandbox_manager=Manager(),
        config_manager=_memory_config_manager(),
    )

    created: list[str] = []
    real_mkdtemp = tempfile.mkdtemp

    def _tracking_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    with (
        patch.object(agent, "emit_progress", lambda *a, **k: None),
        patch.object(
            agent, "_search_code_context", AsyncMock(return_value=CodeContext())
        ),
        patch.object(agent, "_plan", AsyncMock(return_value="do the thing")),
        patch.object(
            agent,
            "_generate_code",
            AsyncMock(return_value=("print(1)", "one.py")),
        ),
        patch.object(
            agent,
            "_execute_in_sandbox",
            AsyncMock(return_value={"stdout": "1", "stderr": "", "exit_code": 0}),
        ),
        patch.object(agent, "_evaluate_output", AsyncMock(return_value=(True, "ok"))),
        patch.object(agent, "should_use_rlm_for_query", lambda *a, **k: False),
        patch("cogniverse_agents.coding_agent.tempfile.mkdtemp", _tracking_mkdtemp),
    ):
        out = await agent._process_impl(
            CodingInput(task="add two numbers", tenant_id="acme:acme", max_iterations=1)
        )

    assert out is not None
    assert created, "a workspace must have been created"
    assert not Path(created[0]).exists(), "workspace temp dir must be cleaned up"


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_code", "accepted"), [(7, False), (7, True), (0, False)])
async def test_sandbox_exhaustion_preserves_failed_execution(
    monkeypatch, exit_code, accepted
):
    from contextlib import asynccontextmanager

    class Manager:
        @asynccontextmanager
        async def task_session(self, agent_type, tenant_id):
            yield object()

    agent = CodingAgent(
        CodingDeps(tenant_id="prodfixagents:outcome"),
        config_manager=_memory_config_manager(),
        sandbox_manager=Manager(),
    )
    monkeypatch.setattr(agent, "_plan", AsyncMock(return_value="run the program"))
    monkeypatch.setattr(
        agent,
        "_generate_code",
        AsyncMock(return_value=("raise SystemExit(7)", "exit_seven.py")),
    )
    monkeypatch.setattr(
        agent, "_evaluate_output", AsyncMock(return_value=(accepted, "rejected"))
    )
    monkeypatch.setattr(
        agent,
        "_execute_in_sandbox",
        AsyncMock(
            return_value={
                "exit_code": exit_code,
                "stdout": "",
                "stderr": "controlled failure\n",
            }
        ),
    )
    output = await agent._process_impl(
        CodingInput(task="run", tenant_id="prodfixagents:outcome", max_iterations=2)
    )
    assert output.success is False
    assert (
        output.error
        == f"Coding task failed after 2 iteration(s): Exit code: {exit_code}\nstderr: controlled failure\n\nFeedback: rejected"
    )
    assert output.summary == output.error
    assert output.iterations_used == 2
    assert (
        output.execution_results
        == [{"exit_code": exit_code, "stdout": "", "stderr": "controlled failure\n"}]
        * 2
    )
