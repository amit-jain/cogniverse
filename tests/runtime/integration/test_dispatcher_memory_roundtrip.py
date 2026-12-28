"""Round-trip integration test for AgentDispatcher memory auto-init.

Verifies the full chain: AgentDispatcher._init_agent_memory → real
MemoryAwareMixin.initialize_memory → real Mem0 → real Vespa. The agent
should end up able to write a memory and read it back.

Before this fix the dispatcher passed tenant_id through
every execution path but never called initialize_memory(), so agents had
memory capability but it was dormant in production. This test exercises
the production code path through real services.
"""

import asyncio
import importlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import cogniverse_runtime.agent_dispatcher as agent_dispatcher
from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.optimizer.strategy_learner import (
    Strategy,
    StrategyLearner,
    StrategyStoreError,
    strategy_namespace,
)
from cogniverse_core.memory.federation import FederationService, org_trunk_tenant_id
from cogniverse_core.memory.manager import (
    Mem0MemoryManager,
    MemoryManagerDroppedError,
)
from cogniverse_core.memory.schema import build_default_registry
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.config_loader import ConfigLoader
from tests.runtime.integration.conftest import _build_memory_manager
from tests.utils.async_polling import wait_for_vespa_indexing
from tests.utils.llm_config import get_llm_base_url, get_llm_model
from tests.utils.memory_store import InMemoryConfigStore

TENANT = "test:unit"
TRUNK = org_trunk_tenant_id(TENANT)
SHELF = "readers_after_eviction"
TENANT_FACT = "The Lisbon office closes at six on Fridays"
TENANT_SUBJECT = "office:lisbon:hours"
TRUNK_FACT = "Every office keeps its visitor log for ninety days"
TRUNK_SUBJECT = "office:all:visitor_log"


@pytest.fixture
def real_dispatcher(config_manager, schema_loader):
    """Construct a real AgentDispatcher wired to the test Vespa via DI."""
    return AgentDispatcher(
        agent_registry=AgentRegistry(
            tenant_id="test:unit", config_manager=config_manager
        ),
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


class _RealMemoryAgent(MemoryAwareMixin):
    """Minimal agent that inherits MemoryAwareMixin — no other base classes.

    The dispatcher's _init_agent_memory only requires the agent to inherit
    from MemoryAwareMixin and accept the standard initialize_memory args.
    """

    def __init__(self):
        super().__init__()


@pytest.mark.integration
class TestDispatcherMemoryRoundTrip:
    def test_init_agent_memory_enables_real_memory(
        self, real_dispatcher, vespa_instance, memory_manager
    ):
        """The dispatcher's auto-init must result in is_memory_enabled() == True
        and the agent must be able to talk to the real Mem0 backend through
        the manager. This is the round-trip the previous unit test couldn't
        cover because it mocked everything."""
        agent = _RealMemoryAgent()

        # Before init: memory is off.
        assert agent.is_memory_enabled() is False

        # Production wiring: dispatcher initializes memory for this agent.
        real_dispatcher._init_agent_memory(
            agent, agent_name="roundtrip_test_agent", tenant_id="test:unit"
        )

        # After init: memory must be enabled with a real manager.
        assert agent.is_memory_enabled() is True, (
            "_init_agent_memory must set up a real Mem0 backend, not silently no-op"
        )
        assert agent.memory_manager is not None
        assert agent._memory_tenant_id == "test:unit"
        assert agent._memory_agent_name == "roundtrip_test_agent"

    def test_dispatcher_initialized_agent_can_write_and_read_memory(
        self, real_dispatcher, vespa_instance, memory_manager
    ):
        """End-to-end: after dispatcher init, the agent must successfully
        store a memory in real Vespa and retrieve it via Mem0 search.

        This is the test that would have caught the original audit bug:
        if the dispatcher silently skipped memory init (or initialized
        with the wrong port), this round-trip would fail because the
        write would go to the wrong place or the search would return
        nothing.
        """
        agent = _RealMemoryAgent()
        real_dispatcher._init_agent_memory(
            agent,
            agent_name="dispatcher_rt_agent",
            tenant_id="test:unit",
        )

        memory_id = agent.update_memory("I prefer responses that include code examples")
        assert memory_id is True, (
            "update_memory must return True after a successful Mem0 write"
        )

        wait_for_vespa_indexing(delay=5, description="memory indexing")

        context = agent.get_relevant_context("code examples preference", top_k=5)
        assert context is not None, (
            "Newly stored memory should be findable via real Vespa search "
            "after indexing — if context is None the dispatcher's memory "
            "init didn't actually wire the agent to the test backend"
        )
        assert "code" in context.lower() or "example" in context.lower()

        agent.clear_memory()

    def test_non_mixin_agent_is_no_op(self, real_dispatcher):
        """Agents that don't inherit MemoryAwareMixin (e.g., ImageSearchAgent)
        must NOT raise when passed to the dispatcher's init helper. The helper
        is best-effort enrichment, not a hard dependency."""

        class _NonMemoryAgent:
            pass

        agent = _NonMemoryAgent()
        # Must not raise.
        real_dispatcher._init_agent_memory(
            agent, agent_name="non_memory", tenant_id="test:unit"
        )


def _stored(manager, tenant_id):
    return [
        row["memory"]
        for row in manager.get_all_memories(tenant_id=tenant_id, agent_name=SHELF)
    ]


def _store_one(manager, tenant_id, fact, subject):
    """Leave exactly ``fact`` on the shelf of ``tenant_id`` and wait until a
    read returns it. A partition deployed moments ago refuses its first
    feeds, so the write is repeated until the store takes it."""
    deadline = time.monotonic() + 120
    while True:
        try:
            manager.clear_agent_memory(tenant_id, SHELF)
            manager.add_memory(
                content=fact,
                tenant_id=tenant_id,
                agent_name=SHELF,
                metadata={"kind": "tenant_instruction", "subject_key": subject},
                infer=False,
            )
            break
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)
    while _stored(manager, tenant_id) != [fact]:
        if time.monotonic() > deadline:
            raise AssertionError(
                f"{tenant_id} holds {_stored(manager, tenant_id)}, not [{fact!r}]"
            )
        time.sleep(1)


@pytest.fixture(scope="module")
def stored_facts(
    vespa_instance, config_manager, schema_loader, text_embedder_url, memory_manager
):
    """One fact on the tenant's shelf and one on its org trunk's, the trunk's
    partition deployed here."""
    trunk = Mem0MemoryManager(tenant_id=TRUNK)
    trunk.initialize(
        backend_host="http://localhost",
        backend_port=vespa_instance["http_port"],
        backend_config_port=vespa_instance["config_port"],
        base_schema_name="agent_memories",
        llm_model=get_llm_model(),
        embedding_model="google/embeddinggemma-2",
        llm_base_url=get_llm_base_url(),
        embedder_base_url=text_embedder_url,
        auto_create_schema=True,
        config_manager=config_manager,
        schema_loader=schema_loader,
        knowledge_registry=build_default_registry(),
    )
    _store_one(trunk, TRUNK, TRUNK_FACT, TRUNK_SUBJECT)
    _store_one(memory_manager, TENANT, TENANT_FACT, TENANT_SUBJECT)
    yield
    Mem0MemoryManager._instances.clear()


def _evict_every_tenant():
    """What the registry does to its least recently used tenant at capacity."""
    Mem0MemoryManager._instances.clear()


async def _built(dispatcher, agent_name):
    """The agent as the dispatcher builds it for a request."""
    class_path = ConfigLoader.AGENT_CLASSES[agent_name]
    module_path, class_name = class_path.split(":")
    agent_cls, deps_cls, _ = agent_dispatcher._resolve_generic_agent_classes(
        class_path, importlib.import_module(module_path), class_name
    )
    return await dispatcher._build_generic_agent(
        agent_name, TENANT, agent_cls, deps_cls
    )


@pytest.mark.integration
class TestReadersAfterTheRegistryEvictsTheTenant:
    def test_an_agent_reads_its_memories_through_the_tenants_current_manager(
        self, real_dispatcher, stored_facts
    ):
        agent = _RealMemoryAgent()
        real_dispatcher._init_agent_memory(agent, agent_name=SHELF, tenant_id=TENANT)
        assert agent.relevant_memories("when does the Lisbon office close") == [
            TENANT_FACT
        ]
        bound = agent.memory_manager

        _evict_every_tenant()

        assert agent.relevant_memories("when does the Lisbon office close") == [
            TENANT_FACT
        ]
        assert agent.memory_manager is Mem0MemoryManager(TENANT)
        assert agent.memory_manager is not bound

    @pytest.mark.asyncio
    async def test_the_document_agent_a_worker_prepared_reads_after_an_eviction(
        self, real_dispatcher, stored_facts
    ):
        agent = await real_dispatcher._document_search_agent(TENANT)
        await asyncio.to_thread(agent.prepare)
        bound = agent.memory_manager

        _evict_every_tenant()

        assert await asyncio.to_thread(
            agent.relevant_memories,
            "when does the Lisbon office close",
            memory_name=SHELF,
        ) == [TENANT_FACT]
        assert agent.memory_manager is Mem0MemoryManager(TENANT)
        assert agent.memory_manager is not bound

    def test_an_agent_reads_the_org_trunk_no_one_else_opened(
        self, real_dispatcher, stored_facts
    ):
        _evict_every_tenant()
        agent = _RealMemoryAgent()
        real_dispatcher._init_agent_memory(agent, agent_name=SHELF, tenant_id=TENANT)
        agent.enable_org_trunk_federation(True)

        recalled = agent.relevant_memories("what do the offices keep to", top_k=5)

        assert sorted(recalled) == sorted([TENANT_FACT, TRUNK_FACT])

    @pytest.mark.asyncio
    async def test_the_summarization_agent_reads_the_tenants_memories(
        self, real_dispatcher, stored_facts
    ):
        agent = await _built(real_dispatcher, "knowledge_summarization_agent")
        _evict_every_tenant()

        rows = agent._fetch_filtered(
            TENANT, SHELF, [TENANT_SUBJECT], ["tenant_instruction"], None, None
        )

        assert [row["memory"] for row in rows] == [TENANT_FACT]

    @pytest.mark.asyncio
    async def test_the_temporal_agent_reads_the_tenants_memories(
        self, real_dispatcher, stored_facts
    ):
        agent = await _built(real_dispatcher, "temporal_reasoning_agent")
        _evict_every_tenant()

        rows = agent._fetch_subject_rows(TENANT, SHELF, TENANT_SUBJECT)

        assert [row["memory"] for row in rows] == [TENANT_FACT]

    @pytest.mark.asyncio
    async def test_federation_reads_the_tenant_and_its_org_trunk(
        self, real_dispatcher, stored_facts
    ):
        agent = await _built(real_dispatcher, "cross_tenant_comparison_agent")
        _evict_every_tenant()

        rows = FederationService(agent._mm_factory, agent._registry).federated_get_all(
            TENANT, SHELF
        )

        assert [(row["memory"], row["_federation_origin"]) for row in rows] == [
            (TENANT_FACT, "tenant"),
            (TRUNK_FACT, "org_trunk"),
        ]

    def test_readers_together_build_the_tenants_store_once(
        self, real_dispatcher, stored_facts, monkeypatch
    ):
        _evict_every_tenant()
        builds = []
        build = Mem0MemoryManager._build_and_store_memory

        def counted(self, **settings):
            builds.append(self.tenant_id)
            build(self, **settings)

        monkeypatch.setattr(Mem0MemoryManager, "_build_and_store_memory", counted)
        readers = 8
        together = threading.Barrier(readers, timeout=60)

        def read():
            together.wait()
            return _stored(real_dispatcher._tenant_memory(TENANT), TENANT)

        with ThreadPoolExecutor(max_workers=readers) as pool:
            answers = [
                future.result(timeout=120)
                for future in [pool.submit(read) for _ in range(readers)]
            ]

        assert answers == [[TENANT_FACT]] * readers
        assert builds == [TENANT]

    def test_a_store_that_does_not_answer_raises_with_tenant_and_endpoint(
        self, stored_facts, schema_loader, text_embedder_url, unused_tcp_port
    ):
        """Nothing listens where the system config says the store is. A
        tenant with no partition on record is answered without the store; a
        tenant with one is not answered at all."""
        import httpr

        from cogniverse_core.memory.manager import affirm_memory_profile
        from cogniverse_runtime.memory_init import TenantMemoryUnavailableError

        store = InMemoryConfigStore()
        store.initialize()
        nowhere = ConfigManager(store=store)
        nowhere.set_system_config(
            SystemConfig(
                backend_url="http://localhost",
                backend_port=unused_tcp_port,
                inference_service_urls={"vllm_omni_embed": text_embedder_url},
            )
        )
        affirm_memory_profile(nowhere)
        dispatcher = AgentDispatcher(
            agent_registry=AgentRegistry(tenant_id=TENANT, config_manager=nowhere),
            config_manager=nowhere,
            schema_loader=schema_loader,
        )
        _evict_every_tenant()
        without_partition = dispatcher._tenant_memory(TENANT)
        assert _stored(without_partition, TENANT) == []
        without_partition._resolve_backend().schema_registry.register_schema(
            tenant_id=TENANT,
            base_schema_name="agent_memories",
            full_schema_name="agent_memories_test_unit",
            schema_definition="{}",
        )
        _evict_every_tenant()

        with pytest.raises(TenantMemoryUnavailableError) as raised:
            dispatcher._tenant_memory(TENANT)

        assert str(raised.value) == (
            f"The memory store of tenant test:unit at "
            f"http://localhost:{unused_tcp_port} is unavailable: error sending "
            f"request for url (http://localhost:{unused_tcp_port}/search/)"
        )
        assert type(raised.value.__cause__) is httpr.ConnectError
        _evict_every_tenant()


PASS_AGENTS = ("search_agent", "summarizer_agent", "detailed_report_agent")
FIRST = "Split a question of two parts into two searches before ranking"
SECOND = "Name the profile whose content type the request asks about"


def _strategy(agent, text):
    return Strategy(
        text=text,
        applies_when="always",
        agent=agent,
        level="org",
        confidence=0.8,
        source="pattern_extraction",
        tenant_id=TENANT,
        trace_count=10,
    )


def _strategy_memory(agent, text):
    return (
        f"I prefer the following approach for {agent}: {text} I use this when always."
    )


def _strategies_held(manager, agent, expected):
    """The strategy memories the tenant holds for ``agent``, sorted, read
    until they are ``expected`` or a minute has passed."""
    deadline = time.monotonic() + 60
    while True:
        held = sorted(
            row["memory"]
            for row in manager.get_all_memories(
                tenant_id=TENANT, agent_name=strategy_namespace(agent)
            )
        )
        if held == expected or time.monotonic() > deadline:
            return held
        time.sleep(1)


@pytest.fixture
def writers_manager(
    vespa_instance, config_manager, schema_loader, text_embedder_url, stored_facts
):
    """Builds the tenant's manager as the job that distils strategies holds
    it, with no knowledge registry (``optimization_cli._tenant_memory``),
    in place of whatever the registry held; no strategy is held before or
    after."""

    def build():
        return _build_memory_manager(
            vespa_instance,
            config_manager,
            schema_loader,
            text_embedder_url,
            llm_model=get_llm_model(),
            llm_base_url=get_llm_base_url(),
        )

    def clear():
        manager = build()
        for agent in PASS_AGENTS:
            manager.clear_agent_memory(TENANT, strategy_namespace(agent))
        for agent in PASS_AGENTS:
            assert _strategies_held(manager, agent, []) == []

    clear()
    yield build
    clear()
    _evict_every_tenant()


@pytest.mark.integration
class TestAStrategyPassAndAnEvictedManager:
    def test_passes_under_way_when_the_registry_evicts_store_all_of_theirs(
        self, writers_manager, monkeypatch
    ):
        manager = writers_manager()
        learner = StrategyLearner(memory_manager=manager, tenant_id=TENANT)
        every_first_stored = threading.Event()
        first_stored = threading.Barrier(
            len(PASS_AGENTS), action=every_first_stored.set
        )
        evicted = threading.Event()
        add_memory = manager.add_memory

        def add_and_wait_for_the_eviction(**record):
            memory_id = add_memory(**record)
            if FIRST in record["content"]:
                first_stored.wait(timeout=120)
                assert evicted.wait(timeout=120)
            return memory_id

        monkeypatch.setattr(manager, "add_memory", add_and_wait_for_the_eviction)

        with ThreadPoolExecutor(len(PASS_AGENTS)) as pool:
            passes = [
                pool.submit(
                    learner._store_pass,
                    [_strategy(agent, FIRST), _strategy(agent, SECOND)],
                )
                for agent in PASS_AGENTS
            ]
            deadline = time.monotonic() + 120
            while not every_first_stored.wait(timeout=1):
                for stored in passes:
                    if stored.done():
                        stored.result()
                assert time.monotonic() < deadline, "a pass did not store its first"
            _evict_every_tenant()
            evicted.set()
            for stored in passes:
                stored.result(timeout=180)

        current = writers_manager()
        assert current is not manager
        for agent in PASS_AGENTS:
            both = sorted(
                [_strategy_memory(agent, FIRST), _strategy_memory(agent, SECOND)]
            )
            assert _strategies_held(current, agent, both) == both
        with pytest.raises(MemoryManagerDroppedError):
            manager.holds_store()

    def test_a_pass_on_a_manager_the_registry_dropped_raises_and_stores_nothing(
        self, writers_manager
    ):
        manager = writers_manager()
        learner = StrategyLearner(memory_manager=manager, tenant_id=TENANT)
        _evict_every_tenant()

        with pytest.raises(StrategyStoreError) as failed:
            learner._store_pass(
                [_strategy("search_agent", FIRST), _strategy("search_agent", SECOND)]
            )

        assert str(failed.value) == (
            "storing strategy 1 of 2 for search_agent failed: "
            "MemoryManagerDroppedError: The memory manager of tenant test:unit "
            "was dropped from its registry and holds no store; withdrew the 0 "
            "stored before it"
        )
        assert type(failed.value.__cause__) is MemoryManagerDroppedError
        current = writers_manager()
        time.sleep(3)
        assert _strategies_held(current, "search_agent", []) == []
