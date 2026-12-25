"""A failed orchestration reaches its consumers as a failure.

Real OrchestratorAgent, AgentRegistry, AgentDispatcher and the
``/agents/{name}/process`` route, all over ``httpx.ASGITransport``: the
orchestrator's child calls are real HTTP against an ASGI child service, and
the request itself is real HTTP against the runtime router. The plan is
prepared so the assertions pin the outcome, not an LM's step choice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import nullcontext

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.memory_aware_mixin import request_learning
from cogniverse_agents.orchestrator_agent import (
    ORCHESTRATION_STEP_CONTEXT_KEY,
    AccumulatedEvidence,
    AgentStep,
    OrchestrationPlan,
    OrchestratorAgent,
    OrchestratorDeps,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_foundation.telemetry.config import TelemetryConfig
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.routers import agents as agents_router
from cogniverse_sdk.interfaces.workflow_store import WorkflowTemplate

pytestmark = pytest.mark.integration

TENANT = "prodfixagents:outcome"
CHILD_ERROR = (
    "HTTPStatusError: Server error '503 Service Unavailable' for url "
    "'http://children/child/second'\nFor more information check: "
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503"
)


REMEMBERED_PLAN = (
    "Executed 2/2 steps (2 successful). Agents: first, second. "
    "Plan: two required sources"
)


def _build_outage(tenant: str) -> RuntimeError:
    """What ``_init_memory_for_tenant_locked`` raises when Mem0 cannot be built."""
    return RuntimeError(
        f"orchestrator_agent memory for tenant '{tenant}' did not initialize: "
        "Mem0 could not be built"
    )


class _Runtime:
    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []
        self.contexts: list[dict] = []
        self.memory_writes: list[tuple[str, str]] = []
        self.failure_writes: list[tuple[str, str]] = []
        self.together = asyncio.Barrier(2)
        self.memory_release = threading.Event()
        self.memory_release.set()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.client: httpx.AsyncClient | None = None
        self.dispatcher: AgentDispatcher | None = None
        self.agent: OrchestratorAgent | None = None
        self.plan_outcomes: list[str] = []
        self.plan_hints: list[str] = []
        self.planned: list[tuple[str, str]] = []
        self.recall_error: Exception | None = None
        self.memory_build_errors: dict[str, Exception] = {}
        self.recalls_together: threading.Barrier | None = None
        self.planning_started = threading.Event()
        self.recall_waits_for_planning = False


@pytest.fixture
async def runtime(monkeypatch):
    state = _Runtime()
    child_app = FastAPI()

    @child_app.post("/child/{name}")
    async def child(name: str, request: Request):
        body = await request.json()
        query = body["query"]
        state.calls.append((name, query, body["context"]["tenant_id"]))
        state.contexts.append(body["context"])
        if query == "held-failure":
            state.entered.set()
            await asyncio.wait_for(state.release.wait(), 10)
            raise HTTPException(503, "child interrupted after acceptance")
        if query == "all-failed" or (query == "mixed" and name == "second"):
            raise HTTPException(503, "child unavailable")
        if query.endswith("-together") and name == "second":
            await asyncio.wait_for(state.together.wait(), 10)
        if query.startswith("empty") and name == "second":
            return {"status": "success", "agent": name, "results": []}
        return {"status": "success", "answer": f"{name}:{query}"}

    config_manager = create_default_config_manager()
    registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
    for name in ("first", "second"):
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url="http://children",
                process_endpoint=f"/child/{name}",
                capabilities=["text_generation"],
            )
        )

    class PreparedOrchestrator(OrchestratorAgent):
        async def _create_plan(
            self,
            query,
            conversation_context,
            gateway_context,
            *,
            available_agents,
            **planning,
        ):
            state.plan_outcomes.append(planning["past_outcomes"])
            state.plan_hints.append(gateway_context)
            state.planned.append((query, planning["past_outcomes"]))
            return OrchestrationPlan(
                query=query,
                reasoning="two required sources",
                steps=[
                    AgentStep(
                        agent_name=name, input_data={"query": query}, reasoning=name
                    )
                    for name in ("first", "second")
                ],
            )

        async def _iterative_retrieval_loop(self, query, plan, **kwargs):
            executed = await self._execute_plan(
                plan,
                tenant_id=kwargs["tenant_id"],
                workflow_id=kwargs["workflow_id"],
                execution_order_sink=kwargs["execution_order_sink"],
                agent_observations_sink=kwargs["agent_observations_sink"],
            )
            kwargs["agent_results_sink"].update(executed)
            return AccumulatedEvidence(iterations_executed=1, exit_reason="sufficient")

        def _ensure_memory_for_tenant(self, tenant_id):
            if state.recalls_together is not None:
                state.recalls_together.wait(10)
            if tenant_id in state.memory_build_errors:
                raise state.memory_build_errors[tenant_id]

        async def _tenant_planning(self, tenant_id):
            state.planning_started.set()
            return await super()._tenant_planning(tenant_id)

        def get_relevant_context(self, query):
            """What Mem0 answers: every remembered summary, numbered."""
            if state.recall_waits_for_planning:
                assert state.planning_started.wait(5) is True
            if state.recall_error is not None:
                raise state.recall_error
            return "\n\n".join(
                f"{i}. {summary}"
                for i, (_, summary) in enumerate(state.memory_writes, 1)
            )

        def remember_success(self, query, summary):
            assert state.memory_release.wait(10) is True
            state.memory_writes.append((query, summary))

        def remember_failure(self, query, reason):
            state.failure_writes.append((query, reason))

        async def _semantic_router_lm_context(self, tenant_id):
            return nullcontext()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=child_app)
    ) as children:
        agent = PreparedOrchestrator(
            deps=OrchestratorDeps(), registry=registry, config_manager=config_manager
        )
        agent.telemetry_manager = TelemetryManager(TelemetryConfig(enabled=False))
        agent.workflow_intelligence = None
        agent._http_client_override = children
        state.agent = agent

        class PreparedDispatcher(AgentDispatcher):
            async def _get_or_build_orchestrator(self, tenant_id):
                return agent

            def consult_egress_policy(self, agent_name):
                return None

            def _verify_egress(self, agent_name, tenant_id):
                return None

            async def dispatch(self, agent_name, query, context, top_k=10):
                result = await self._execute_orchestration_task(
                    query, context, context["tenant_id"]
                )
                self._stamp_answer(result)
                return result

            def _init_agent_memory(self, *args, **kwargs):
                return None

            def _bind_graph_manager(self, *args, **kwargs):
                return None

        dispatcher = PreparedDispatcher(registry, config_manager, schema_loader=None)
        state.dispatcher = dispatcher
        monkeypatch.setattr(agents_router, "_ensure_dispatcher", lambda: dispatcher)
        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime"
        ) as client:
            state.client = client
            yield state


async def _post(state: _Runtime, query: str, tenant: str = TENANT) -> dict:
    response = await state.client.post(
        "/agents/orchestrator_agent/process",
        json={
            "agent_name": "orchestrator_agent",
            "query": query,
            "context": {"tenant_id": tenant},
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _process(state: _Runtime, query: str, tenant: str = TENANT) -> dict:
    """The response, once the memory writes it queued have landed."""
    result = await _post(state, query, tenant)
    assert await drain_background_memory_writes(10.0) is True
    return result


@pytest.mark.asyncio
async def test_every_step_failing_is_not_an_answer(runtime):
    result = await _process(runtime, "all-failed")

    assert result["status"] == "failed"
    assert result["message"] == "No orchestration step completed successfully"
    assert "answer" not in result
    output = result["orchestration_result"]["final_output"]
    assert output["status"] == "failed"
    assert output["aggregated_content"] == ""
    assert sorted(output["results"]) == ["first", "second"]
    assert output["results"]["second"] == {
        "status": "error",
        "message": CHILD_ERROR,
    }
    assert runtime.memory_writes == []
    assert runtime.failure_writes == []
    assert runtime.calls == [
        ("first", "all-failed", TENANT),
        ("second", "all-failed", TENANT),
    ]


@pytest.mark.asyncio
async def test_one_step_failing_keeps_the_other_step_s_answer(runtime):
    result = await _process(runtime, "mixed")

    assert result["status"] == "partial"
    assert result["message"] == "Some orchestration steps did not complete successfully"
    assert result["answer"] == "first:mixed"
    output = result["orchestration_result"]["final_output"]
    assert output["status"] == "partial"
    assert output["results"]["first"] == {"status": "success", "answer": "first:mixed"}
    assert output["results"]["second"] == {"status": "error", "message": CHILD_ERROR}
    assert runtime.memory_writes == []
    assert runtime.failure_writes == []


@pytest.mark.asyncio
async def test_every_step_succeeding_is_a_success_and_is_remembered(runtime):
    result = await _process(runtime, "fine")

    assert result["status"] == "success"
    assert result["answer"] == ("first:fine\n\nsecond:fine")
    assert result["orchestration_result"]["final_output"]["status"] == "success"
    assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]


@pytest.mark.asyncio
async def test_a_search_that_came_back_empty_is_remembered_as_a_failure(runtime):
    result = await _process(runtime, "empty")

    assert result["orchestration_result"]["final_output"]["results"]["second"] == {
        "status": "success",
        "agent": "second",
        "results": [],
    }
    assert runtime.memory_writes == []
    assert runtime.failure_writes == [("empty", "no results from second")]


@pytest.mark.asyncio
async def test_concurrent_runs_each_remember_their_own_outcome(runtime):
    empty, fine = await asyncio.wait_for(
        asyncio.gather(
            _post(runtime, "empty-together"), _post(runtime, "fine-together")
        ),
        20,
    )
    assert await drain_background_memory_writes(10.0) is True

    assert (empty["status"], fine["status"]) == ("success", "success")
    assert runtime.memory_writes == [
        (
            "fine-together",
            "Executed 2/2 steps (2 successful). Agents: first, second. Plan: two required sources",
        )
    ]
    assert runtime.failure_writes == [("empty-together", "no results from second")]


@pytest.mark.asyncio
async def test_every_step_is_dispatched_as_a_step_of_the_run(runtime):
    """Each child request names itself a step, so the runtime that serves it
    does not file it in the wiki as an interaction of its own."""
    result = await _process(runtime, "fine")

    assert result["status"] == "success"
    assert runtime.contexts == [
        {"tenant_id": TENANT, ORCHESTRATION_STEP_CONTEXT_KEY: True},
        {"tenant_id": TENANT, ORCHESTRATION_STEP_CONTEXT_KEY: True},
    ]


class _LearnedTemplate:
    """Workflow intelligence whose one template runs ``agents``."""

    def __init__(self, *agents: str):
        self.template = WorkflowTemplate(
            template_id="workflow-learned",
            name="comparison planned_search workflow",
            description="learned",
            query_patterns=["fine"],
            task_sequence=[
                {"agent": agent, "task": "process", "dependencies": []}
                for agent in agents
            ],
            expected_execution_time=None,
            success_rate=None,
        )

    def _find_matching_template(self, query):
        return self.template

    async def record_workflow_execution(self, plan):
        return None


@pytest.mark.asyncio
async def test_the_planner_is_hinted_only_with_a_template_it_can_run(runtime):
    """A template learned from a planned search names agents the planner
    cannot plan with; one of the tenant's own agents is offered."""
    runtime.agent.workflow_intelligence = _LearnedTemplate(
        "first", "search_plan_agent", "cited_answer_agent"
    )
    await _process(runtime, "fine")
    runtime.agent.workflow_intelligence = _LearnedTemplate("first", "second")
    await _process(runtime, "fine")

    sequence = json.dumps(
        [
            {"agent": agent, "task": "process", "dependencies": []}
            for agent in ("first", "second")
        ]
    )
    assert runtime.plan_hints == [
        "",
        "matched_template=comparison planned_search workflow "
        f"suggested_sequence={sequence}",
    ]


class _RecordedWorkflows:
    def __init__(self):
        self.queries: list[str] = []

    def _find_matching_template(self, query):
        return None

    async def record_workflow_execution(self, plan):
        self.queries.append(plan.original_query)


@pytest.mark.asyncio
async def test_a_run_that_does_not_learn_leaves_nothing_and_tells_its_steps(runtime):
    runtime.agent.workflow_intelligence = _RecordedWorkflows()

    learned = await _process(runtime, "fine")
    with request_learning(False):
        unlearned = await _process(runtime, "fine")
        unlearned_empty = await _process(runtime, "empty")

    assert (unlearned["status"], unlearned["answer"]) == (
        learned["status"],
        learned["answer"],
    )
    assert unlearned_empty["status"] == "success"
    assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]
    assert runtime.failure_writes == []
    assert runtime.agent.workflow_intelligence.queries == ["fine"]
    step = {"tenant_id": TENANT, ORCHESTRATION_STEP_CONTEXT_KEY: True}
    assert runtime.contexts == [step] * 2 + [{**step, "learn": False}] * 4


@pytest.mark.asyncio
async def test_the_answer_returns_while_its_success_memory_is_still_being_written(
    runtime,
):
    runtime.memory_release.clear()
    try:
        result = await asyncio.wait_for(_post(runtime, "fine"), 10)
        writes_when_answered = list(runtime.memory_writes)
    finally:
        runtime.memory_release.set()
    assert await drain_background_memory_writes(10.0) is True

    assert result["status"] == "success"
    assert writes_when_answered == []
    assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]


@pytest.mark.asyncio
async def test_a_failing_request_does_not_take_a_concurrent_one_with_it(runtime):
    pending = asyncio.create_task(
        _process(runtime, "held-failure", "prodfixagents:held")
    )
    try:
        await asyncio.wait_for(runtime.entered.wait(), 10)
        succeeded = await asyncio.wait_for(_process(runtime, "fine"), 10)
        assert succeeded["status"] == "success"
        assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]
    finally:
        runtime.release.set()

    failed = await asyncio.wait_for(pending, 10)
    assert failed["status"] == "failed"
    assert "answer" not in failed
    assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]
    assert sorted(runtime.calls) == [
        ("first", "fine", TENANT),
        ("first", "held-failure", "prodfixagents:held"),
        ("second", "fine", TENANT),
        ("second", "held-failure", "prodfixagents:held"),
    ]


async def _a2a_final_event(runtime, query: str):
    """Drive the A2A executor and return the task's final status event."""
    from a2a.server.events import EventQueue

    from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor

    executor = CogniverseAgentExecutor(runtime.dispatcher)
    queue = EventQueue()
    await executor._execute_non_streaming(
        "orchestrator_agent",
        query,
        {"tenant_id": TENANT},
        10,
        "task-1",
        "context-1",
        queue,
    )
    event = await queue.dequeue_event()
    while not event.final:
        event = await queue.dequeue_event()
    assert await drain_background_memory_writes(10.0) is True
    return event


@pytest.mark.asyncio
async def test_a_failed_orchestration_is_a_failed_a2a_task(runtime):
    """No step answered, so the task ends failed and carries no answer."""
    from a2a.types import TaskState
    from a2a.utils import get_message_text

    event = await _a2a_final_event(runtime, "all-failed")

    assert event.status.state is TaskState.failed
    assert json.loads(get_message_text(event.status.message)) == {
        "type": "error",
        "agent": "orchestrator_agent",
        "error_type": "NoAnswerError",
        "message": (
            "Agent 'orchestrator_agent' failed with NoAnswerError. "
            "See runtime logs for detail."
        ),
    }
    assert runtime.memory_writes == []
    assert runtime.failure_writes == []


@pytest.mark.asyncio
async def test_a_partial_orchestration_carries_its_answer_to_a2a(runtime):
    """A partial run answered, so it ends in the state an answered run ends in."""
    from a2a.types import TaskState
    from a2a.utils import get_message_text

    event = await _a2a_final_event(runtime, "mixed")

    assert event.status.state is TaskState.input_required
    payload = json.loads(get_message_text(event.status.message))
    assert payload["status"] == "partial"
    assert payload["orchestration_result"]["final_output"]["status"] == "partial"
    assert payload["answer"] == "first:mixed"
    assert runtime.memory_writes == []
    assert runtime.failure_writes == []


@pytest.mark.asyncio
async def test_a_remembered_plan_reaches_the_next_plan_for_the_tenant(runtime):
    first = await _process(runtime, "fine")
    second = await _process(runtime, "fine")

    assert [
        response["orchestration_result"]["metadata"]["memory_recall_error"]
        for response in (first, second)
    ] == [None, None]
    assert runtime.plan_outcomes == ["", f"1. {REMEMBERED_PLAN}"]


@pytest.mark.asyncio
async def test_two_remembered_plans_are_both_offered(runtime):
    await _process(runtime, "fine")
    await _process(runtime, "fine")
    await _process(runtime, "fine")

    assert runtime.plan_outcomes[2] == (f"1. {REMEMBERED_PLAN}\n\n2. {REMEMBERED_PLAN}")


@pytest.mark.asyncio
async def test_recall_runs_while_the_tenants_agents_are_read(runtime):
    """Recall blocks until planning's agent read has started: run one after
    the other, the request would wait on itself and fail."""
    runtime.recall_waits_for_planning = True

    result = await asyncio.wait_for(_process(runtime, "fine"), 15)

    assert result["status"] == "success"
    assert runtime.plan_outcomes == [""]


@pytest.mark.parametrize("outage", ["search", "build"])
@pytest.mark.asyncio
async def test_an_unreachable_memory_plans_without_past_outcomes_and_says_so(
    runtime, outage, caplog
):
    """Past outcomes only steer the planner: a memory outage, at the search or
    at the tenant's first-touch build, plans without them and records why in
    the response, so it never reads as a tenant with nothing remembered."""
    if outage == "search":
        runtime.recall_error = ConnectionError("mem0 vector store refused")
        recorded = "ConnectionError: mem0 vector store refused"
    else:
        runtime.memory_build_errors[TENANT] = _build_outage(TENANT)
        recorded = f"RuntimeError: {_build_outage(TENANT)}"

    with caplog.at_level(
        logging.WARNING, logger="cogniverse_agents.orchestrator_agent"
    ):
        result = await _process(runtime, "fine")

    assert result["status"] == "success"
    assert result["answer"] == "first:fine\n\nsecond:fine"
    assert result["orchestration_result"]["metadata"]["memory_recall_error"] == (
        recorded
    )
    assert runtime.plan_outcomes == [""]
    assert sorted(runtime.calls) == [
        ("first", "fine", TENANT),
        ("second", "fine", TENANT),
    ]
    assert runtime.memory_writes == [("fine", REMEMBERED_PLAN)]
    assert [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Planning for tenant")
    ] == [
        f"Planning for tenant {TENANT} without past outcomes; memory recall "
        f"failed: {recorded}"
    ]


@pytest.mark.asyncio
async def test_one_tenants_memory_outage_is_recorded_only_on_its_own_request(
    runtime,
):
    """Two tenants recall at once, one with its memory down: only that
    tenant's request records the outage, and the other plans from its memory."""
    other = "prodfixagents:held"
    await _process(runtime, "fine")
    runtime.planned.clear()
    runtime.memory_build_errors[other] = _build_outage(other)
    runtime.recalls_together = threading.Barrier(2)

    healthy, down = await asyncio.wait_for(
        asyncio.gather(_post(runtime, "fine"), _post(runtime, "fine-down", other)),
        20,
    )
    assert await drain_background_memory_writes(10.0) is True

    assert (healthy["status"], down["status"]) == ("success", "success")
    assert [
        response["orchestration_result"]["metadata"]["memory_recall_error"]
        for response in (healthy, down)
    ] == [None, f"RuntimeError: {_build_outage(other)}"]
    assert sorted(runtime.planned) == [
        ("fine", f"1. {REMEMBERED_PLAN}"),
        ("fine-down", ""),
    ]
