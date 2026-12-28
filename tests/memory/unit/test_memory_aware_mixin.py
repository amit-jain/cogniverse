"""
Unit tests for MemoryAwareMixin
"""

from unittest.mock import MagicMock, call, patch

import pytest

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The injected ConfigManager the mixin reads, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


class MockAgentWithMemory(MemoryAwareMixin):
    """Mock agent class using memory mixin for testing"""

    def __init__(self):
        super().__init__()
        self.bind_config_manager(_memory_config_manager())


# Default memory init kwargs for tests (all required params)
MEMORY_INIT_DEFAULTS = {
    "backend_host": "http://localhost",
    "backend_port": 8080,
    "llm_model": "test-llm",
    "embedding_model": "google/embeddinggemma-2",
    "llm_base_url": "http://cogniverse-vllm-llm-student:8000/v1",
    "embedder_base_url": "http://localhost:8000",
    "config_manager": MagicMock(),
    "schema_loader": MagicMock(),
}


class TestMemoryAwareMixin:
    """Test MemoryAwareMixin"""

    @pytest.fixture
    def agent(self):
        """Create test agent"""
        return MockAgentWithMemory()

    @pytest.fixture
    def mock_memory_manager(self):
        """Create mock memory manager"""
        manager = MagicMock()
        manager.config = MagicMock()
        manager.config.enabled = True
        manager.config.retrieval_top_k = 5
        return manager

    def test_initialization(self, agent):
        """Test mixin initialization"""
        assert agent.memory_manager is None
        assert agent._memory_agent_name is None
        assert agent._memory_tenant_id is None
        assert agent._memory_initialized is False

    def test_is_memory_enabled_false_by_default(self, agent):
        """Test memory is disabled by default"""
        assert agent.is_memory_enabled() is False

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_initialize_memory_success(self, mock_manager_class, agent):
        """Test successful memory initialization"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()  # Mem0 uses .memory attribute
        mock_manager_class.return_value = mock_manager

        # Initialize memory
        success = agent.initialize_memory(
            "test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS
        )

        assert success is True
        assert agent._memory_agent_name == "test_agent"
        assert agent._memory_tenant_id == "test_tenant"
        assert agent._memory_initialized is True

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_initialize_memory_requires_the_llm_endpoint(
        self, mock_manager_class, agent
    ):
        """Mem0's fact extraction calls the LLM endpoint; a caller that names
        none is refused before any manager is built."""
        without_llm = {
            k: v for k, v in MEMORY_INIT_DEFAULTS.items() if k != "llm_base_url"
        }

        with pytest.raises(TypeError) as excinfo:
            agent.initialize_memory("test_agent", "test_tenant", **without_llm)

        assert str(excinfo.value) == (
            "MemoryAwareMixin.initialize_memory() missing 1 required "
            "keyword-only argument: 'llm_base_url'"
        )
        assert mock_manager_class.call_args_list == []
        assert agent.is_memory_enabled() is False

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_initialize_memory_with_vespa_config(self, mock_manager_class, agent):
        """Test memory initialization with Vespa configuration"""
        from cogniverse_core.memory.schema import KnowledgeRegistry

        mock_manager = MagicMock()
        mock_manager.memory = None  # Not initialized yet
        mock_manager_class.return_value = mock_manager

        mock_cm = MagicMock()
        mock_sl = MagicMock()
        success = agent.initialize_memory(
            "test_agent",
            "test_tenant",
            backend_host="backend.local",
            backend_port=9090,
            llm_model="test-llm",
            embedding_model="google/embeddinggemma-2",
            llm_base_url="http://cogniverse-vllm-llm-student:8000/v1",
            embedder_base_url="http://embedder.local:8000",
            config_manager=mock_cm,
            schema_loader=mock_sl,
        )

        assert success is True
        mock_manager.initialize.assert_called_once()
        kwargs = mock_manager.initialize.call_args.kwargs
        # MemoryAwareMixin wires knowledge_registry into initialize so
        # the schema layer (provenance + trust + contradiction) actually
        # runs in production. The instance type is what matters; the
        # registry contents are validated elsewhere.
        registry = kwargs.pop("knowledge_registry", None)
        assert isinstance(registry, KnowledgeRegistry), (
            "MemoryAwareMixin.initialize_memory must pass a KnowledgeRegistry "
            f"to Mem0MemoryManager.initialize; got {type(registry)!r}"
        )
        assert kwargs == {
            "backend_host": "backend.local",
            "backend_port": 9090,
            "llm_model": "test-llm",
            "embedding_model": "google/embeddinggemma-2",
            "llm_base_url": "http://cogniverse-vllm-llm-student:8000/v1",
            "llm_api_key": None,
            "embedder_base_url": "http://embedder.local:8000",
            "config_manager": mock_cm,
            "schema_loader": mock_sl,
            "backend_config_port": None,
            "base_schema_name": "agent_memories",
            "auto_create_schema": True,
        }

    def test_get_relevant_context_without_initialization(self, agent):
        """Test getting context without initialization"""
        context = agent.get_relevant_context("test query")
        assert context is None

    def test_update_memory_without_initialization(self, agent):
        """Test updating memory without initialization"""
        success = agent.update_memory("test content")
        assert success is False

    def test_get_memory_state_without_initialization(self, agent):
        """Test getting memory state without initialization"""
        state = agent.get_memory_state()
        assert state is None

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_relevant_context(self, mock_manager_class, agent):
        """Test getting relevant context"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.return_value = [
            {"memory": "Context 1"},
            {"memory": "Context 2"},
        ]
        mock_manager_class.return_value = mock_manager

        # Initialize and get context
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        context = agent.get_relevant_context("test query")

        assert context is not None
        assert "Context 1" in context
        assert "Context 2" in context
        mock_manager.search_memory.assert_called_once()

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_relevant_context_raises_on_search_failure(
        self, mock_manager_class, agent
    ):
        """Tenant-side memory outages must surface instead of returning None."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.side_effect = RuntimeError("memory backend down")
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        with pytest.raises(RuntimeError, match="memory backend down"):
            agent.get_relevant_context("test query")

        mock_manager.search_memory.assert_called_once()

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_relevant_context_reads_only_memories_at_the_least_score(
        self, mock_manager_class, agent
    ):
        """``min_score`` is asked of the store, which returns what reaches it."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.return_value = [{"memory": "Near", "score": 0.7}]
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        assert agent.get_relevant_context("test query", min_score=0.58) == "1. Near"
        assert mock_manager.search_memory.call_args_list == [
            call(
                query="test query",
                tenant_id="test_tenant",
                agent_name="test_agent",
                top_k=5,
                min_score=0.58,
            )
        ]

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_the_planner_reads_close_outcomes_then_the_nearest_learned_plans(
        self, mock_manager_class
    ):
        """Two reads of the tenant's memory, together: the planner's own name
        with the least closeness, the learned plans' name with none."""
        import asyncio

        from cogniverse_agents.search_plan_agent import (
            LEARNED_PLANS_MEMORY,
            PAST_OUTCOME_MIN_CLOSENESS,
            SEARCH_PLAN_AGENT,
            SearchPlanAgent,
            SearchPlanDeps,
        )

        held = {
            SEARCH_PLAN_AGENT: [{"memory": "SUCCESS - pier"}],
            LEARNED_PLANS_MEMORY: [
                {"memory": "LEARNED PLAN - a"},
                {"memory": "LEARNED PLAN - b"},
            ],
        }
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.side_effect = lambda **asked: held[
            asked["agent_name"]
        ]
        mock_manager_class.return_value = mock_manager
        planner = SearchPlanAgent(deps=SearchPlanDeps())
        planner.initialize_memory(
            SEARCH_PLAN_AGENT, "test_tenant", **MEMORY_INIT_DEFAULTS
        )

        async def asked_together():
            return await asyncio.gather(
                *(planner.past_outcomes("pier notes", "test_tenant") for _ in range(8))
            )

        assert (
            asyncio.run(asked_together())
            == ["1. SUCCESS - pier\n\n2. LEARNED PLAN - a\n\n3. LEARNED PLAN - b"] * 8
        )
        asked = [c.kwargs for c in mock_manager.search_memory.call_args_list]
        outcomes = {
            "query": "pier notes",
            "tenant_id": "test_tenant",
            "agent_name": SEARCH_PLAN_AGENT,
            "top_k": 5,
            "min_score": PAST_OUTCOME_MIN_CLOSENESS,
        }
        learned = {**outcomes, "agent_name": LEARNED_PLANS_MEMORY, "min_score": None}
        assert sorted(asked, key=lambda kwargs: kwargs["agent_name"]) == (
            [outcomes] * 8 + [learned] * 8
        )

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_learned_plans_that_cannot_be_read_fail_the_planners_recall(
        self, mock_manager_class
    ):
        """An unreadable learned-plan memory is not read as no learned plan."""
        import asyncio

        from cogniverse_agents.search_plan_agent import (
            LEARNED_PLANS_MEMORY,
            SEARCH_PLAN_AGENT,
            SearchPlanAgent,
            SearchPlanDeps,
        )

        def search(**asked):
            if asked["agent_name"] == LEARNED_PLANS_MEMORY:
                raise RuntimeError("memory backend down")
            return [{"memory": "SUCCESS - pier"}]

        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.side_effect = search
        mock_manager_class.return_value = mock_manager
        planner = SearchPlanAgent(deps=SearchPlanDeps())
        planner.initialize_memory(
            SEARCH_PLAN_AGENT, "test_tenant", **MEMORY_INIT_DEFAULTS
        )

        with pytest.raises(RuntimeError, match="memory backend down"):
            asyncio.run(planner.past_outcomes("pier notes", "test_tenant"))

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_relevant_context_with_a_least_score_raises_on_search_failure(
        self, mock_manager_class, agent
    ):
        """A store that cannot be searched is not read as nothing close enough."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.side_effect = RuntimeError("memory backend down")
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        with pytest.raises(RuntimeError, match="memory backend down"):
            agent.get_relevant_context("test query", min_score=0.58)

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_relevant_context_raises_on_federated_trunk_failure(
        self, mock_manager_class, agent
    ):
        """Org-trunk failures must surface when federation is enabled."""

        class _TenantManager:
            def __init__(self):
                self.memory = object()
                self._knowledge_registry = object()
                self.search_calls = 0

            def search_memory(self, **kwargs):
                self.search_calls += 1
                return [{"memory": "tenant context"}]

        class _TrunkManager:
            def __init__(self):
                self.memory = object()
                self.search_calls = 0

            def search_memory(self, **kwargs):
                self.search_calls += 1
                raise RuntimeError("org trunk down")

        tenant_manager = _TenantManager()
        trunk_manager = _TrunkManager()

        agent._memory_tenant_id = "test_tenant"
        agent._memory_agent_name = "test_agent"
        agent.memory_manager = tenant_manager

        with patch(
            "cogniverse_core.memory.manager.Mem0MemoryManager",
            return_value=trunk_manager,
        ):
            with pytest.raises(RuntimeError, match="org trunk down"):
                agent._federate_with_org_trunk(
                    "test query", [{"memory": "tenant context"}], 5
                )

        assert tenant_manager.search_calls == 0
        assert trunk_manager.search_calls == 1

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_update_memory(self, mock_manager_class, agent):
        """Test updating memory"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_123"
        mock_manager_class.return_value = mock_manager

        # Initialize and update
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        success = agent.update_memory("test content")

        assert success is True
        mock_manager.add_memory.assert_called_once_with(
            content="test content",
            tenant_id="test_tenant",
            agent_name="test_agent",
            metadata=None,
            infer=True,
        )

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_session_id_auto_stamped_on_metadata(self, mock_manager_class, agent):
        """When set_session_id is active, update_memory adds session_id to metadata."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_456"
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        agent.set_session_id("s_session_a")
        agent.update_memory("scratch", metadata={"kind": "session_scratch"})

        call = mock_manager.add_memory.call_args
        assert call.kwargs["metadata"] == {
            "kind": "session_scratch",
            "session_id": "s_session_a",
        }

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_session_id_does_not_overwrite_caller_value(
        self, mock_manager_class, agent
    ):
        """Caller-supplied session_id wins over the dispatcher-set value."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_xy"
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        agent.set_session_id("s_dispatcher")
        agent.update_memory(
            "scratch",
            metadata={"kind": "session_scratch", "session_id": "s_caller_explicit"},
        )

        call = mock_manager.add_memory.call_args
        assert call.kwargs["metadata"]["session_id"] == "s_caller_explicit"

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_set_session_id_none_clears(self, mock_manager_class, agent):
        """Clearing the session id leaves metadata untouched on subsequent writes."""
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_z"
        mock_manager_class.return_value = mock_manager

        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        agent.set_session_id("s_open")
        agent.set_session_id(None)
        agent.update_memory("after-close", metadata={"kind": "entity_fact"})

        call = mock_manager.add_memory.call_args
        assert "session_id" not in (call.kwargs["metadata"] or {})

    def test_set_session_id_rejects_empty_string(self, agent):
        """Empty / whitespace session ids never reach a write."""
        with pytest.raises(ValueError, match="non-empty"):
            agent.set_session_id("")
        with pytest.raises(ValueError, match="non-empty"):
            agent.set_session_id("   ")

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_clear_memory(self, mock_manager_class, agent):
        """Test clearing memory"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.clear_agent_memory.return_value = True
        mock_manager_class.return_value = mock_manager

        # Initialize and clear
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)
        assert agent._memory_initialized is True

        success = agent.clear_memory()

        assert success is True
        mock_manager.clear_agent_memory.assert_called_once()

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_inject_context_into_prompt(self, mock_manager_class, agent):
        """Test injecting context into prompt"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.return_value = [
            {"memory": "Context 1"},
        ]
        mock_manager_class.return_value = mock_manager

        # Initialize
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        # Inject context
        original_prompt = "Answer the query"
        enhanced_prompt = agent.inject_context_into_prompt(
            original_prompt, "test query"
        )

        assert original_prompt in enhanced_prompt
        assert "Context 1" in enhanced_prompt
        assert "Relevant Context from Memory" in enhanced_prompt

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_inject_context_no_results(self, mock_manager_class, agent):
        """Test injecting context when no results found"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.search_memory.return_value = []
        mock_manager_class.return_value = mock_manager

        # Initialize
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        # Inject context
        original_prompt = "Answer the query"
        enhanced_prompt = agent.inject_context_into_prompt(
            original_prompt, "test query"
        )

        # Should return original prompt unchanged
        assert enhanced_prompt == original_prompt

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_remember_success(self, mock_manager_class, agent):
        """Test remembering successful interaction"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_123"
        mock_manager_class.return_value = mock_manager

        # Initialize
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        # Remember success
        success = agent.remember_success("test query", "test result", {"key": "value"})

        assert success is True
        kwargs = dict(mock_manager.add_memory.call_args.kwargs)
        assert kwargs.pop("content") == (
            "SUCCESS - Successfully answered: test query. The answer was: test result"
        )
        assert kwargs == {
            "tenant_id": agent._memory_tenant_id,
            "agent_name": "test_agent",
            "metadata": {"key": "value"},
            "infer": False,
        }

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_remember_failure(self, mock_manager_class, agent):
        """Test remembering failed interaction"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_123"
        mock_manager_class.return_value = mock_manager

        # Initialize
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        # Remember failure
        success = agent.remember_failure("test query", "test error")

        assert success is True
        kwargs = dict(mock_manager.add_memory.call_args.kwargs)
        assert kwargs.pop("content") == (
            "FAILURE - Failed attempt: test query. Error encountered: test error"
        )
        assert kwargs == {
            "tenant_id": agent._memory_tenant_id,
            "agent_name": "test_agent",
            "metadata": None,
            "infer": False,
        }

    @pytest.mark.asyncio
    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    async def test_a_background_write_keeps_the_tenant_and_session_that_queued_it(
        self, mock_manager_class, agent
    ):
        """The write runs after the response, by when a shared agent instance
        may be serving another tenant; it still lands in the tenant and
        session of the request that queued it."""
        import threading

        from cogniverse_agents.background_memory_writes import (
            MEMORY_WRITE_CONCURRENCY,
            drain_background_memory_writes,
            get_background_memory_writer,
        )

        release = threading.Event()
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.add_memory.return_value = "mem_123"
        mock_manager_class.return_value = mock_manager
        agent.initialize_memory("test_agent", "tenant_a", **MEMORY_INIT_DEFAULTS)
        agent.set_session_id("session-a")

        # Occupy every writer thread so this write waits in the queue.
        for _ in range(MEMORY_WRITE_CONCURRENCY):
            get_background_memory_writer().submit(
                lambda: release.wait(5), tenant_id="other", agent_name="blocker"
            )
        queued = agent.write_memory_in_background(
            agent.remember_success, "test query", "test result"
        )
        agent._memory_tenant_id = "tenant_b"
        agent.set_session_id(None)
        release.set()
        assert await drain_background_memory_writes(5.0) is True

        assert queued is True
        call = mock_manager.add_memory.call_args
        assert call.kwargs["tenant_id"] == "tenant_a"
        assert call.kwargs["metadata"] == {"session_id": "session-a"}
        assert "test query" in call.kwargs["content"]

    @staticmethod
    def _per_tenant_managers(mock_manager_class):
        """Mem0MemoryManager is one instance per tenant; so is this double."""
        managers = {}

        def manager_for(tenant_id):
            if tenant_id not in managers:
                manager = MagicMock(name=f"mem0[{tenant_id}]")
                manager.memory = MagicMock()
                manager.add_memory.return_value = f"mem-{tenant_id}"
                managers[tenant_id] = manager
            return managers[tenant_id]

        mock_manager_class.side_effect = lambda tenant_id: manager_for(tenant_id)
        return managers

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_a_request_writes_through_its_own_tenants_manager_after_a_rebind(
        self, mock_manager_class, agent
    ):
        """A shared agent last bound to tenant B still writes tenant A's
        request through A's manager."""
        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        managers = self._per_tenant_managers(mock_manager_class)
        agent.initialize_memory("test_agent", "tenant_a", **MEMORY_INIT_DEFAULTS)
        agent.initialize_memory("test_agent", "tenant_b", **MEMORY_INIT_DEFAULTS)

        _MEMORY_TENANT_ID.set("tenant_a")
        written = agent.update_memory("a fact", infer=False)

        assert written is True
        assert managers["tenant_b"].add_memory.call_count == 0
        assert managers["tenant_a"].add_memory.call_args.kwargs["tenant_id"] == (
            "tenant_a"
        )

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_a_request_for_an_unbound_tenant_gets_no_other_tenants_memory(
        self, mock_manager_class, agent
    ):
        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        managers = self._per_tenant_managers(mock_manager_class)
        agent.initialize_memory("test_agent", "tenant_a", **MEMORY_INIT_DEFAULTS)

        _MEMORY_TENANT_ID.set("tenant_c")
        enabled = agent.is_memory_enabled()
        written = agent.update_memory("c fact", infer=False)

        assert enabled is False
        assert written is False
        assert managers["tenant_a"].add_memory.call_count == 0

    def test_a_directly_bound_manager_serves_a_request_for_its_tenant(self, agent):
        """Callers that bind memory by assignment (the knowledge router) keep
        working inside a request for that tenant."""
        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        manager = MagicMock()
        manager.add_memory.return_value = "mem-1"
        agent.memory_manager = manager
        agent._memory_tenant_id = "tenant_k"
        agent._memory_agent_name = "knowledge_agent"
        agent._memory_initialized = True

        _MEMORY_TENANT_ID.set("tenant_k")
        written = agent.update_memory("k fact", infer=False)

        assert written is True
        assert manager.add_memory.call_args.kwargs["tenant_id"] == "tenant_k"
        assert manager.add_memory.call_args.kwargs["agent_name"] == "knowledge_agent"

    @pytest.mark.asyncio
    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    async def test_a_queued_write_keeps_its_tenants_manager_after_a_rebind(
        self, mock_manager_class, agent
    ):
        import threading

        from cogniverse_agents.background_memory_writes import (
            MEMORY_WRITE_CONCURRENCY,
            drain_background_memory_writes,
            get_background_memory_writer,
        )

        managers = self._per_tenant_managers(mock_manager_class)
        release = threading.Event()
        agent.initialize_memory("test_agent", "tenant_a", **MEMORY_INIT_DEFAULTS)
        for _ in range(MEMORY_WRITE_CONCURRENCY):
            get_background_memory_writer().submit(
                lambda: release.wait(5), tenant_id="other", agent_name="blocker"
            )
        queued = agent.write_memory_in_background(
            agent.remember_success, "a query", "a result"
        )
        agent.initialize_memory("test_agent", "tenant_b", **MEMORY_INIT_DEFAULTS)
        release.set()
        assert await drain_background_memory_writes(5.0) is True

        assert queued is True
        assert managers["tenant_b"].add_memory.call_count == 0
        assert "a query" in managers["tenant_a"].add_memory.call_args.kwargs["content"]

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_no_request_tenant_on_a_multi_tenant_agent_gets_no_memory(
        self, mock_manager_class, agent, caplog
    ):
        """Without a request tenant, an agent that has bound two tenants cannot
        tell whose memory a call means, so it uses neither and says so once."""
        import logging

        managers = self._per_tenant_managers(mock_manager_class)
        agent.initialize_memory("test_agent", "acme:a", **MEMORY_INIT_DEFAULTS)
        agent.initialize_memory("test_agent", "acme:b", **MEMORY_INIT_DEFAULTS)

        with caplog.at_level(logging.WARNING):
            first = agent.update_memory("a fact", infer=False)
            second = agent.update_memory("another fact", infer=False)

        assert first is False
        assert second is False
        assert managers["acme:a"].add_memory.call_count == 0
        assert managers["acme:b"].add_memory.call_count == 0
        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.name == "cogniverse_agents.memory_aware_mixin"
            and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "test_agent" in warnings[0]

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_no_request_tenant_on_a_single_tenant_agent_keeps_its_memory(
        self, mock_manager_class, agent
    ):
        managers = self._per_tenant_managers(mock_manager_class)
        agent.initialize_memory("test_agent", "acme:a", **MEMORY_INIT_DEFAULTS)

        written = agent.update_memory("a fact", infer=False)

        assert written is True
        assert managers["acme:a"].add_memory.call_args.kwargs["tenant_id"] == "acme:a"

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_one_write_reads_manager_agent_and_tenant_from_one_binding(
        self, mock_manager_class, agent
    ):
        """A re-init for another tenant landing mid-write cannot pair this
        write's manager with the other tenant's id."""
        calls = []

        class RebindingManager:
            memory = MagicMock()

            @property
            def add_memory(self):
                # Runs between the write's manager read and its tenant read.
                agent.initialize_memory("test_agent", "acme:b", **MEMORY_INIT_DEFAULTS)
                return lambda **kwargs: calls.append(kwargs) or "mem-a"

        managers = {"acme:a": RebindingManager(), "acme:b": MagicMock()}
        mock_manager_class.side_effect = lambda tenant_id: managers[tenant_id]
        agent.initialize_memory("test_agent", "acme:a", **MEMORY_INIT_DEFAULTS)

        written = agent.update_memory("a fact", infer=False)

        assert written is True
        assert [c["tenant_id"] for c in calls] == ["acme:a"]
        assert managers["acme:b"].add_memory.call_count == 0

    def test_binding_the_same_tenant_in_another_form_keeps_the_manager(self, agent):
        from cogniverse_agents.memory_aware_mixin import clear_request_tenant

        manager = MagicMock()
        agent.memory_manager = manager
        agent._memory_tenant_id = "acme"
        agent._memory_agent_name = "knowledge_agent"
        agent._memory_initialized = True

        agent.set_tenant_for_context("acme:acme")
        in_request = agent.memory_manager
        clear_request_tenant()

        assert in_request is manager
        assert agent.memory_manager is manager

    @patch("cogniverse_agents.memory_aware_mixin.Mem0MemoryManager")
    def test_get_memory_summary(self, mock_manager_class, agent):
        """Test getting memory summary"""
        # Setup mock
        mock_manager = MagicMock()
        mock_manager.memory = MagicMock()
        mock_manager.get_memory_stats.return_value = {
            "total_memories": 5,
            "enabled": True,
        }
        mock_manager_class.return_value = mock_manager

        # Initialize
        agent.initialize_memory("test_agent", "test_tenant", **MEMORY_INIT_DEFAULTS)

        # Get summary
        summary = agent.get_memory_summary()

        assert summary["enabled"] is True
        assert summary["agent_name"] == "test_agent"
        assert summary["tenant_id"] == "test_tenant"
        assert summary["initialized"] is True
        assert summary["total_memories"] == 5

    def test_get_memory_summary_uninitialized(self, agent):
        """Test getting memory summary when uninitialized"""
        summary = agent.get_memory_summary()

        assert summary["enabled"] is False
        assert summary["initialized"] is False


class TestTenantInstructionsFaultContract:
    """A ConfigStore outage is distinguishable from a tenant with no instructions."""

    def _agent_with_manager(self, manager):
        agent = MockAgentWithMemory()
        agent._memory_tenant_id = "acme:prod"
        agent._config_manager = manager
        return agent

    def test_status_vocabulary_is_the_wire_contract(self):
        from cogniverse_agents.memory_aware_mixin import (
            TENANT_INSTRUCTIONS_LOADED,
            TENANT_INSTRUCTIONS_NONE,
            TENANT_INSTRUCTIONS_SPAN_ATTRIBUTE,
            TENANT_INSTRUCTIONS_UNAVAILABLE,
        )

        assert TENANT_INSTRUCTIONS_LOADED == "loaded"
        assert TENANT_INSTRUCTIONS_NONE == "none"
        assert TENANT_INSTRUCTIONS_UNAVAILABLE == "unavailable"
        assert TENANT_INSTRUCTIONS_SPAN_ATTRIBUTE == "enrichment.tenant_instructions"

    def test_loaded_instructions_carry_loaded_status(self):
        manager = MagicMock()
        manager.get_tenant_instructions_config.return_value = {"text": "Be terse."}
        agent = self._agent_with_manager(manager)
        assert agent._get_tenant_instructions() == ("Be terse.", "loaded")

    def test_absent_instructions_carry_none_status(self):
        manager = MagicMock()
        manager.get_tenant_instructions_config.return_value = None
        agent = self._agent_with_manager(manager)
        assert agent._get_tenant_instructions() == (None, "none")

    def test_store_outage_carries_unavailable_status(self):
        manager = MagicMock()
        manager.get_tenant_instructions_config.side_effect = ConnectionError(
            "config store down"
        )
        agent = self._agent_with_manager(manager)
        assert agent._get_tenant_instructions() == (None, "unavailable")

    def test_inject_context_records_unavailable_status_on_agent(self):
        manager = MagicMock()
        manager.get_tenant_instructions_config.side_effect = ConnectionError(
            "config store down"
        )
        agent = self._agent_with_manager(manager)
        prompt = agent.inject_context_into_prompt("Answer the query", "q")
        assert prompt == "Answer the query"
        assert agent.last_tenant_instructions_status == "unavailable"

    def test_inject_context_records_loaded_status_on_agent(self):
        manager = MagicMock()
        manager.get_tenant_instructions_config.return_value = {"text": "Be terse."}
        agent = self._agent_with_manager(manager)
        prompt = agent.inject_context_into_prompt("Answer the query", "q")
        assert "## Tenant Instructions\nBe terse." in prompt
        assert agent.last_tenant_instructions_status == "loaded"

    def test_inject_context_span_attribute_marks_unavailable(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test-tenant-instructions")

        manager = MagicMock()
        manager.get_tenant_instructions_config.side_effect = ConnectionError(
            "config store down"
        )
        agent = self._agent_with_manager(manager)
        with tracer.start_as_current_span("dispatch"):
            agent.inject_context_into_prompt("Answer the query", "q")

        (span,) = exporter.get_finished_spans()
        assert span.attributes["enrichment.tenant_instructions"] == "unavailable"

    def test_concurrent_requests_mark_their_own_span(self):
        import threading

        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test-tenant-instructions-concurrency")

        def _by_tenant(tenant_id):
            if tenant_id == "acme:down":
                raise ConnectionError("config store down")
            return {"text": "Be terse."}

        manager = MagicMock()
        manager.get_tenant_instructions_config.side_effect = _by_tenant
        agent = self._agent_with_manager(manager)

        barrier = threading.Barrier(2)
        failures = []

        def _run(tenant_id):
            try:
                _MEMORY_TENANT_ID.set(tenant_id)
                barrier.wait(timeout=10)
                with tracer.start_as_current_span(f"dispatch-{tenant_id}"):
                    agent.inject_context_into_prompt("Answer the query", "q")
            except Exception as exc:  # noqa: BLE001 - surfaced via assert below
                failures.append(exc)

        threads = [
            threading.Thread(target=_run, args=("acme:down",)),
            threading.Thread(target=_run, args=("acme:up",)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert failures == []
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert (
            spans["dispatch-acme:down"].attributes["enrichment.tenant_instructions"]
            == "unavailable"
        )
        assert (
            spans["dispatch-acme:up"].attributes["enrichment.tenant_instructions"]
            == "loaded"
        )


class _Reader(MemoryAwareMixin):
    """The mixin alone, bound to a manager as ``initialize_memory`` binds it."""


def _reader(manager, tenant_id="acme:prod"):
    reader = _Reader()
    reader.memory_manager = manager
    reader._memory_tenant_id = tenant_id
    reader._memory_agent_name = "reader"
    reader._memory_initialized = True
    reader.set_tenant_for_context(tenant_id)
    return reader


def _manager(rows, registry=None):
    manager = MagicMock()
    manager.search_memory.return_value = rows
    manager._knowledge_registry = registry
    return manager


class TestAnAgentWhoseManagerTheRegistryDropped:
    def _dropped(self):
        from cogniverse_core.memory.manager import MemoryManagerDroppedError

        dropped = _manager([])
        dropped.holds_store.side_effect = MemoryManagerDroppedError("dropped")
        dropped.search_memory.side_effect = MemoryManagerDroppedError("dropped")
        return dropped

    def test_it_takes_the_tenants_manager_again_and_reads_its_memories(self):
        dropped = self._dropped()
        current = _manager([{"id": "m1", "memory": "kept"}])
        tenant_memory = MagicMock(return_value=current)
        reader = _reader(dropped)
        reader.bind_tenant_memory(tenant_memory)

        assert reader.relevant_memories("what is kept") == ["kept"]
        assert reader.relevant_memories("what is kept") == ["kept"]

        assert tenant_memory.call_args_list == [call("acme:prod")]
        assert dropped.search_memory.call_count == 0
        assert reader.memory_manager is current
        assert (
            current.search_memory.call_args_list
            == [
                call(
                    query="what is kept",
                    tenant_id="acme:prod",
                    agent_name="reader",
                    top_k=5,
                    min_score=None,
                )
            ]
            * 2
        )

    def test_readers_together_all_read_through_the_tenants_manager(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        dropped = self._dropped()
        current = _manager([{"id": "m1", "memory": "kept"}])
        tenant_memory = MagicMock(return_value=current)
        reader = _reader(dropped)
        reader.bind_tenant_memory(tenant_memory)
        readers = 8
        together = threading.Barrier(readers, timeout=30)

        def read():
            reader.set_tenant_for_context("acme:prod")
            together.wait()
            return reader.relevant_memories("what is kept")

        with ThreadPoolExecutor(max_workers=readers) as pool:
            answers = [
                future.result(timeout=30)
                for future in [pool.submit(read) for _ in range(readers)]
            ]

        assert answers == [["kept"]] * readers
        assert dropped.search_memory.call_count == 0
        assert current.search_memory.call_count == readers
        assert {c.args for c in tenant_memory.call_args_list} == {("acme:prod",)}

    def test_a_tenant_store_that_cannot_be_built_fails_the_read(self):
        reader = _reader(self._dropped())
        reader.bind_tenant_memory(
            MagicMock(side_effect=RuntimeError("store of acme:prod is unavailable"))
        )

        with pytest.raises(RuntimeError) as raised:
            reader.relevant_memories("what is kept")
        assert str(raised.value) == "store of acme:prod is unavailable"

    def test_without_a_way_to_the_tenants_manager_the_read_raises(self):
        from cogniverse_core.memory.manager import MemoryManagerDroppedError

        reader = _reader(self._dropped())

        with pytest.raises(MemoryManagerDroppedError) as raised:
            reader.relevant_memories("what is kept")
        assert str(raised.value) == "dropped"


class TestTheOrgTrunkIsReadThroughItsOwnBuiltManager:
    TRUNK = "acme:_org_trunk"

    def _reader(self, trunk):
        from cogniverse_core.memory.federation import org_trunk_tenant_id

        assert org_trunk_tenant_id("acme:prod") == self.TRUNK
        tenant = _manager(
            [{"id": "t1", "memory": "the tenant's own"}], registry=MagicMock()
        )
        tenant_memory = MagicMock(return_value=trunk)
        reader = _reader(tenant)
        reader.bind_tenant_memory(tenant_memory)
        reader.enable_org_trunk_federation(True)
        return reader, tenant_memory

    def test_the_trunks_memories_follow_the_tenants(self):
        trunk = _manager([{"id": "o1", "memory": "the org's"}])
        trunk.tenant_partition_schema_exists.return_value = True
        reader, tenant_memory = self._reader(trunk)

        assert reader.relevant_memories("whose") == ["the tenant's own", "the org's"]
        assert tenant_memory.call_args_list == [call(self.TRUNK)]
        assert trunk.tenant_partition_schema_exists.call_args_list == [call(self.TRUNK)]
        assert trunk.search_memory.call_args_list == [
            call(
                query="whose",
                tenant_id=self.TRUNK,
                agent_name="reader",
                top_k=5,
                min_score=None,
            )
        ]

    def test_an_org_without_a_trunk_partition_reads_the_tenants_only(self):
        trunk = _manager([{"id": "o1", "memory": "the org's"}])
        trunk.tenant_partition_schema_exists.return_value = False
        reader, tenant_memory = self._reader(trunk)

        assert reader.relevant_memories("whose") == ["the tenant's own"]
        assert tenant_memory.call_args_list == [call(self.TRUNK)]
        assert trunk.search_memory.call_count == 0

    def test_a_trunk_store_that_cannot_be_built_fails_the_read(self):
        reader, tenant_memory = self._reader(_manager([]))
        tenant_memory.side_effect = RuntimeError("store of the trunk is unavailable")

        with pytest.raises(RuntimeError) as raised:
            reader.relevant_memories("whose")
        assert str(raised.value) == "store of the trunk is unavailable"
