"""The search planner reads back the outcomes it remembered for similar
requests.

Real SearchPlanAgent, real Mem0 over real Vespa + EmbeddingGemma 2. An outcome stored
with the agent's own ``remember_plan`` comes back from ``past_outcomes`` for a
similar request, as the statement the planner's prompt carries.
"""

from __future__ import annotations

import asyncio
import socket
import uuid
from pathlib import Path

import pytest

from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.memory_aware_mixin import request_learning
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
def planner(shared_memory_vespa, text_embedder_url):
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
            inference_service_urls={"vllm_omni_embed": text_embedder_url},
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
                embedding_model="google/embeddinggemma-2",
                embedder_base_url=text_embedder_url,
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


ROBOTS = (
    "compare how the documents and the videos describe robot navigation, "
    "and summarize the differences"
)


@pytest.mark.asyncio
async def test_a_remembered_plan_reaches_only_requests_like_its_own(planner):
    """The planner's memory holds one outcome. Requests about the same thing
    read it and requests about something else read nothing, asked together."""
    planner.remember_plan(
        ROBOTS,
        MEMORY_TENANT_ID,
        [
            ("document", ROBOTS, 10),
            ("wiki", ROBOTS, 3),
            ("document", "robot navigation", 10),
            ("video", "robot navigation", 10),
        ],
    )
    assert await drain_background_memory_writes(60.0) is True
    remembered = (
        f"1. SUCCESS - Successfully answered: {ROBOTS}. The answer was: "
        f"document for '{ROBOTS}' found 10; wiki for '{ROBOTS}' found 3; "
        "document for 'robot navigation' found 10; "
        "video for 'robot navigation' found 10"
    )

    like = (
        ROBOTS,
        "how do the videos and the documents differ on robot navigation",
    )
    unlike = (
        "reranker score ensemble",
        "what memory does the router sidecar get and how many queries "
        "fit in one classify request",
        "turn a start and end date into a timestamp range filter",
    )
    asked = (*like, *unlike) * 2

    recalled = await asyncio.gather(
        *(planner.past_outcomes(request, MEMORY_TENANT_ID) for request in asked)
    )

    assert (
        list(zip(asked, recalled))
        == [
            *((request, remembered) for request in like),
            *((request, "") for request in unlike),
        ]
        * 2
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


@pytest.mark.asyncio
async def test_a_request_that_does_not_learn_recalls_but_remembers_nothing(planner):
    """Beside a learning request on the same shared planner, only the learning
    one is remembered, and both read what was remembered before."""
    token = uuid.uuid4().hex[:8]
    known = f"compare the tide tables with the tide code {token}"
    planner.remember_plan(known, MEMORY_TENANT_ID, [("document", known, 1)])
    assert await drain_background_memory_writes(60.0) is True
    remembered = (
        f"SUCCESS - Successfully answered: {known}. The answer was: "
        f"document for '{known}' found 1"
    )

    together = asyncio.Barrier(2)

    async def ask(learn: bool) -> str:
        with request_learning(learn):
            recalled = await planner.past_outcomes(known, MEMORY_TENANT_ID)
            await together.wait()
            query = f"tide question learn={learn} {token}"
            planner.remember_plan(query, MEMORY_TENANT_ID, [("code", query, 1)])
            await together.wait()
            return recalled

    assert await asyncio.gather(ask(True), ask(False)) == [f"1. {remembered}"] * 2
    assert await drain_background_memory_writes(60.0) is True

    planner.set_tenant_for_context(MEMORY_TENANT_ID)
    stored = planner.memory_manager.get_all_memories(
        tenant_id=MEMORY_TENANT_ID, agent_name=planner._memory_agent_name
    )
    learned = f"tide question learn=True {token}"
    assert sorted(row["memory"] for row in stored) == sorted(
        [
            remembered,
            f"SUCCESS - Successfully answered: {learned}. The answer was: "
            f"code for '{learned}' found 1",
        ]
    )
