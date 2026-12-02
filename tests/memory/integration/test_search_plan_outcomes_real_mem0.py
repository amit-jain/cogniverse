"""The search planner reads back the outcomes it remembered for similar
requests.

Real SearchPlanAgent, real Mem0 over real Vespa + DenseOn. An outcome stored
with the agent's own ``remember_plan`` comes back from ``past_outcomes`` for a
similar request, as the statement the planner's prompt carries.
"""

from __future__ import annotations

import socket
import uuid
from pathlib import Path

import pytest

from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.search_plan_agent import SearchPlanAgent, SearchPlanDeps
from cogniverse_core.memory.manager import Mem0MemoryManager
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.tenant_helpers import MEM0_ROUNDTRIP_TENANT_ID, MEMORY_TENANT_ID

pytestmark = [pytest.mark.integration]


def _dead_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def planner(shared_memory_vespa, shared_denseon):
    Mem0MemoryManager._instances.clear()
    agent_name = f"plan_outcomes_{uuid.uuid4().hex[:8]}"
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
            inference_service_urls={"denseon": shared_denseon},
        )
    )
    agent = SearchPlanAgent(deps=SearchPlanDeps())
    agent.bind_config_manager(config_manager)
    for tenant_id in (MEMORY_TENANT_ID, MEM0_ROUNDTRIP_TENANT_ID):
        assert (
            agent.initialize_memory(
                agent_name=agent_name,
                tenant_id=tenant_id,
                backend_host="http://localhost",
                backend_port=shared_memory_vespa["http_port"],
                backend_config_port=shared_memory_vespa["config_port"],
                llm_model="planoutcomes-unused",
                llm_base_url=f"{_dead_port_url()}/v1",
                llm_api_key="planoutcomes-stub",
                embedding_model="lightonai/DenseOn",
                embedder_base_url=shared_denseon,
                config_manager=config_manager,
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
                auto_create_schema=False,
            )
            is True
        )
    try:
        yield agent
    finally:
        for tenant_id in (MEMORY_TENANT_ID, MEM0_ROUNDTRIP_TENANT_ID):
            Mem0MemoryManager(tenant_id=tenant_id).clear_agent_memory(
                tenant_id=tenant_id, agent_name=agent_name
            )
        Mem0MemoryManager._instances.clear()


@pytest.mark.asyncio
async def test_a_remembered_plan_comes_back_for_a_similar_request(planner):
    token = uuid.uuid4().hex[:8]
    query = f"compare the harbour crane notes with the crane code {token}"

    planner.remember_plan(
        query,
        MEMORY_TENANT_ID,
        [("document", query, 2), ("code", "crane booking slots", 3)],
    )
    assert await drain_background_memory_writes(60.0) is True

    assert await planner.past_outcomes(
        f"compare the crane notes against the crane code {token}", MEMORY_TENANT_ID
    ) == (
        f"1. SUCCESS - Successfully answered: {query}. The answer was: "
        f"document for '{query}' found 2; code for 'crane booking slots' found 3"
    )
    assert (
        await planner.past_outcomes(
            f"compare the crane notes against the crane code {token}",
            MEM0_ROUNDTRIP_TENANT_ID,
        )
        == ""
    )


@pytest.mark.asyncio
async def test_a_request_that_found_nothing_is_remembered_as_a_failure(planner):
    token = uuid.uuid4().hex[:8]
    query = f"compare the lighthouse logs with the lighthouse code {token}"

    planner.remember_plan(
        query, MEMORY_TENANT_ID, [("document", query, 0), ("code", "lamp timer", 0)]
    )
    assert await drain_background_memory_writes(60.0) is True

    assert await planner.past_outcomes(query, MEMORY_TENANT_ID) == (
        f"1. FAILURE - Failed attempt: {query}. Error encountered: nothing "
        f"found: document for '{query}' found 0; code for 'lamp timer' found 0"
    )
