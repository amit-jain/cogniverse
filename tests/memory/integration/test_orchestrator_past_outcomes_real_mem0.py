"""The orchestrator plans from the outcomes it remembered for similar queries.

Real OrchestratorAgent, real Mem0 over real Vespa + EmbeddingGemma 2, and the served
model with the adapter the runtime installs. An outcome stored with the
agent's own ``remember_success`` reaches the planner's prompt as its
``past_outcomes`` input; the run stops once the plan is made, since what the
plan then does is not under test. A run whose plan is prepared executes it
against an ASGI child over real HTTP and stores its outcome the way every
finished run does.
"""

from __future__ import annotations

import asyncio
import socket
import uuid
from contextlib import nullcontext
from pathlib import Path

import dspy
import httpx
import pytest
from fastapi import FastAPI

from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.orchestrator_agent import (
    AccumulatedEvidence,
    AgentStep,
    OrchestrationPlan,
    OrchestratorAgent,
    OrchestratorDeps,
    OrchestratorInput,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.memory.manager import Mem0MemoryManager
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SystemConfig,
)
from cogniverse_foundation.dspy.lenient_json_adapter import LenientJSONAdapter
from cogniverse_foundation.telemetry.config import TelemetryConfig
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.tenant_helpers import MEM0_ROUNDTRIP_TENANT_ID, MEMORY_TENANT_ID

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]

SEED_SUMMARY = (
    "Executed 2/2 steps (2 successful). Agents: first, second. "
    "Plan: two required sources"
)


class _Planned(Exception):
    """Raised once the planner has answered, ending the run there."""


def _dead_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def planner_lm():
    from tests.utils.hermetic_llm import MODEL, ensure_llm

    base = ensure_llm()
    if base is None:
        pytest.fail("the serving LM did not resolve; the planner runs on it")
    lm = create_dspy_lm(
        LLMEndpointConfig(model=f"openai/{MODEL}", api_base=base, temperature=0.1)
    )
    lm.cache = False
    return lm


def _children() -> httpx.AsyncClient:
    """An image search that finds nothing."""
    app = FastAPI()

    @app.post("/child/image_search_agent")
    async def image_search():
        return {"status": "success", "agent": "image_search_agent", "results": []}

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app))


def _orchestrator(shared_memory_vespa, embedder_url: str, agent_name: str):
    config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost",
            backend_port=shared_memory_vespa["http_port"],
        )
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=shared_memory_vespa["http_port"],
            inference_service_urls={"vllm_omni_embed": embedder_url},
        )
    )
    registry = AgentRegistry(tenant_id=MEMORY_TENANT_ID, config_manager=config_manager)
    for name in ("first", "second"):
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url="http://children",
                process_endpoint=f"/child/{name}",
                capabilities=["text_generation"],
            )
        )
    registry.register_agent(
        AgentEndpoint(
            name="image_search_agent",
            url="http://children",
            process_endpoint="/child/image_search_agent",
            capabilities=["image_search"],
        )
    )

    class PlanOnlyOrchestrator(OrchestratorAgent):
        def _init_memory_for_tenant_locked(self, tenant_id):
            assert (
                self.initialize_memory(
                    agent_name=agent_name,
                    tenant_id=tenant_id,
                    backend_host="http://localhost",
                    backend_port=shared_memory_vespa["http_port"],
                    backend_config_port=shared_memory_vespa["config_port"],
                    llm_model="pastoutcomes-unused",
                    llm_base_url=f"{_dead_port_url()}/v1",
                    llm_api_key="pastoutcomes-stub",
                    embedding_model="google/embeddinggemma-2",
                    embedder_base_url=embedder_url,
                    config_manager=config_manager,
                    schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
                    auto_create_schema=False,
                )
                is True
            )
            self._memory_initialized_tenants.add(tenant_id)

        async def _create_plan(self, query, *args, **kwargs):
            self.planned_with.append(kwargs["past_outcomes"])
            if query in self.prepared:
                return self.prepared[query]
            await super()._create_plan(query, *args, **kwargs)
            raise _Planned()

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

        async def _semantic_router_lm_context(self, tenant_id):
            return nullcontext()

    agent = PlanOnlyOrchestrator(
        deps=OrchestratorDeps(), registry=registry, config_manager=config_manager
    )
    agent.telemetry_manager = TelemetryManager(TelemetryConfig(enabled=False))
    agent.workflow_intelligence = None
    agent.prepared = {}
    agent.planned_with = []
    return agent


@pytest.fixture
def orchestrator(shared_memory_vespa, text_embedder_url):
    Mem0MemoryManager._instances.clear()
    agent_name = f"orch_outcomes_{uuid.uuid4().hex[:8]}"
    agent = _orchestrator(shared_memory_vespa, text_embedder_url, agent_name)
    try:
        yield agent
    finally:
        for tenant_id in (MEMORY_TENANT_ID, MEM0_ROUNDTRIP_TENANT_ID):
            Mem0MemoryManager(tenant_id=tenant_id).clear_agent_memory(
                tenant_id=tenant_id, agent_name=agent_name
            )
        Mem0MemoryManager._instances.clear()


def _seed(agent, tenant_id: str, query: str) -> str:
    """Store an outcome the way the orchestrator does after a success."""
    agent._ensure_memory_for_tenant(tenant_id)
    agent.set_tenant_for_context(tenant_id)
    assert agent.remember_success(query, SEED_SUMMARY) is True
    return f"SUCCESS - Successfully answered: {query}. The answer was: {SEED_SUMMARY}"


async def _plan(agent, lm, tenant_id: str, query: str) -> None:
    with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
        with pytest.raises(_Planned):
            await agent._process_impl(
                OrchestratorInput(query=query, tenant_id=tenant_id)
            )


def _planner_prompts(lm, query: str) -> list[str]:
    """The user message of every planner call made for ``query``."""
    prompts = []
    for entry in lm.history:
        user = "\n".join(m["content"] for m in entry["messages"] if m["role"] == "user")
        if (
            "[[ ## past_outcomes ## ]]" in user
            and f"[[ ## query ## ]]\n{query}\n" in user
        ):
            prompts.append(user)
    return prompts


def _past_outcomes_block(prompt: str) -> str:
    start = prompt.index("[[ ## past_outcomes ## ]]\n") + len(
        "[[ ## past_outcomes ## ]]\n"
    )
    return prompt[start : prompt.index("\n\n", start)]


@pytest.mark.asyncio
async def test_a_remembered_outcome_reaches_the_planner_for_a_similar_query(
    orchestrator, planner_lm
):
    token = uuid.uuid4().hex[:8]
    stored = _seed(
        orchestrator, MEMORY_TENANT_ID, f"skateboard tricks in a parking lot {token}"
    )
    query = f"skateboarder doing tricks in a car park {token}"
    planner_lm.history.clear()

    await _plan(orchestrator, planner_lm, MEMORY_TENANT_ID, query)

    prompts = _planner_prompts(planner_lm, query)
    assert len(prompts) == 1
    assert _past_outcomes_block(prompts[0]) == f"1. {stored}"


@pytest.mark.asyncio
async def test_a_zero_hit_plan_is_remembered_as_a_failure_not_a_precedent(
    orchestrator, planner_lm
):
    token = uuid.uuid4().hex[:8]
    searched = f"a man wearing a yellow t-shirt {token}"
    orchestrator.prepared[searched] = OrchestrationPlan(
        query=searched,
        reasoning="the shirt is a visual attribute",
        steps=[AgentStep(agent_name="image_search_agent", reasoning="find the shirt")],
    )
    query = f"man in a yellow t-shirt {token}"

    async with _children() as children:
        orchestrator._http_client_override = children
        with dspy.context(lm=planner_lm, adapter=LenientJSONAdapter()):
            await orchestrator._process_impl(
                OrchestratorInput(query=searched, tenant_id=MEMORY_TENANT_ID)
            )
        assert await drain_background_memory_writes(60.0) is True
    planner_lm.history.clear()
    await _plan(orchestrator, planner_lm, MEMORY_TENANT_ID, query)

    prompts = _planner_prompts(planner_lm, query)
    assert len(prompts) == 1
    assert _past_outcomes_block(prompts[0]) == (
        f"1. FAILURE - Failed attempt: {searched}. "
        "Error encountered: no results from image_search_agent"
    )


@pytest.mark.asyncio
async def test_with_nothing_remembered_the_planner_gets_no_past_outcome(
    orchestrator, planner_lm
):
    query = f"people shoveling snow {uuid.uuid4().hex[:8]}"
    planner_lm.history.clear()

    await _plan(orchestrator, planner_lm, MEMORY_TENANT_ID, query)

    prompts = _planner_prompts(planner_lm, query)
    assert len(prompts) == 1
    assert _past_outcomes_block(prompts[0]) == ""


@pytest.mark.asyncio
async def test_concurrent_plans_for_two_tenants_each_see_only_their_own_outcome(
    orchestrator, planner_lm
):
    token = uuid.uuid4().hex[:8]
    stored = {
        tenant_id: _seed(orchestrator, tenant_id, f"man washing a car {token} {i}")
        for i, tenant_id in enumerate((MEMORY_TENANT_ID, MEM0_ROUNDTRIP_TENANT_ID))
    }
    queries = {
        tenant_id: f"someone washing a car {token} {i}"
        for i, tenant_id in enumerate(stored)
    }
    planner_lm.history.clear()
    barrier = asyncio.Barrier(len(queries))

    async def plan(tenant_id):
        await barrier.wait()
        await _plan(orchestrator, planner_lm, tenant_id, queries[tenant_id])

    await asyncio.gather(*(plan(tenant_id) for tenant_id in queries))

    seen = {}
    for tenant_id, query in queries.items():
        prompts = _planner_prompts(planner_lm, query)
        assert len(prompts) == 1
        seen[tenant_id] = _past_outcomes_block(prompts[0])
    assert seen == {tenant_id: f"1. {text}" for tenant_id, text in stored.items()}


@pytest.mark.asyncio
async def test_a_failing_memory_search_plans_without_past_outcomes_naming_the_embedder(
    shared_memory_vespa, planner_lm
):
    """Mem0's embedder is down: the run plans with no past outcomes, runs its
    plan, and records the failed recall naming the embedder it could not
    reach."""
    Mem0MemoryManager._instances.clear()
    dead = _dead_port_url()
    agent = _orchestrator(
        shared_memory_vespa, dead, f"orch_outcomes_{uuid.uuid4().hex[:8]}"
    )
    query = f"a snow shovel {uuid.uuid4().hex[:8]}"
    agent.prepared[query] = OrchestrationPlan(
        query=query,
        reasoning="the shovel is a visual object",
        steps=[AgentStep(agent_name="image_search_agent", reasoning="find it")],
    )
    try:
        async with _children() as children:
            agent._http_client_override = children
            with dspy.context(lm=planner_lm, adapter=LenientJSONAdapter()):
                output = await agent._process_impl(
                    OrchestratorInput(query=query, tenant_id=MEMORY_TENANT_ID)
                )
            assert await drain_background_memory_writes(60.0) is True
    finally:
        Mem0MemoryManager._instances.clear()

    port = dead.rsplit(":", 1)[1]
    assert agent.planned_with == [""]
    assert output.agent_results == {
        "image_search_agent": {
            "agent": "image_search_agent",
            "results": [],
            "status": "success",
        }
    }
    assert output.metadata["memory_recall_error"].split(" (Caused by ")[0] == (
        f"ConnectionError: google/embeddinggemma-2 request to {dead}/v1/embeddings "
        f"failed: HTTPConnectionPool(host='127.0.0.1', port={port}): Max "
        "retries exceeded with url: /v1/embeddings"
    )
