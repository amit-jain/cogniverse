"""Unit tests for AgentDispatcher memory auto-initialization.

Verifies that the dispatcher's ``_init_agent_memory`` helper:
1. Calls ``initialize_memory()`` for any agent inheriting MemoryAwareMixin
2. Silently no-ops for agents that don't inherit the mixin
3. Survives initialize_memory failures (logs but doesn't raise)
4. Sets the tenant for context lookup

Before this fix the dispatcher passed ``tenant_id`` through every execution
path but never called ``initialize_memory()``, so even agents that inherited
MemoryAwareMixin had ``is_memory_enabled() == False`` and silently skipped
strategy/memory injection.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.utils.shipped_agents import serve_shipped_routes
from tests.utils.stub_search import memory_config_manager


@pytest.fixture
def mock_dispatcher():
    """Build a dispatcher with stubbed dependencies — enough to call
    ``_init_agent_memory()`` without spinning up Vespa or Mem0."""
    sys_cfg = MagicMock()
    sys_cfg.backend_url = "http://localhost"
    sys_cfg.backend_port = 8080
    sys_cfg.llm_model = "qwen3:4b"
    sys_cfg.embedding_model = "lightonai/DenseOn"
    sys_cfg.base_url = "http://cogniverse-vllm-llm-student:8000/v1"

    from cogniverse_foundation.config.unified_config import RoutingConfigUnified

    config_manager = MagicMock()
    config_manager.get_system_config.return_value = sys_cfg
    # The gateway build reads the tenant's routing config.
    config_manager.get_routing_config.side_effect = (
        lambda tenant_id, service="gateway_agent": RoutingConfigUnified(
            tenant_id=tenant_id
        )
    )

    schema_loader = MagicMock()
    registry = serve_shipped_routes(MagicMock())
    registry.refresh = AsyncMock()

    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


class _MemoryAgentStub(MemoryAwareMixin):
    """A trivial subclass of MemoryAwareMixin that records calls."""

    def __init__(self):
        super().__init__()
        self.initialize_calls = []
        self.set_tenant_calls = []

    def initialize_memory(self, **kwargs):
        self.initialize_calls.append(kwargs)
        self._memory_initialized = True
        self._memory_agent_name = kwargs.get("agent_name")
        self._memory_tenant_id = kwargs.get("tenant_id")
        self.memory_manager = MagicMock()
        return True

    def set_tenant_for_context(self, tenant_id):
        self.set_tenant_calls.append(tenant_id)
        self._memory_tenant_id = tenant_id


class _NonMemoryAgent:
    """An agent class that does NOT inherit MemoryAwareMixin."""

    pass


@pytest.mark.unit
@pytest.mark.ci_fast
class TestInitAgentMemory:
    def test_calls_initialize_memory_for_mixin_subclass(self, mock_dispatcher):
        """The helper must call ``initialize_memory`` with the right
        agent_name, tenant_id, config_manager, and schema_loader."""
        agent = _MemoryAgentStub()

        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert len(agent.initialize_calls) == 1
        call = agent.initialize_calls[0]
        assert call["agent_name"] == "test_agent"
        assert call["tenant_id"] == "acme"
        assert call["backend_host"] == "http://localhost"
        assert call["backend_port"] == 8080
        assert call["config_manager"] is mock_dispatcher._config_manager
        assert call["schema_loader"] is mock_dispatcher._schema_loader

    @staticmethod
    def _primary(monkeypatch, api_base):
        from types import SimpleNamespace

        from cogniverse_foundation.config.unified_config import LLMEndpointConfig

        primary = LLMEndpointConfig(
            model="openai/google/gemma-4-e4b-it", api_base=api_base
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **k: SimpleNamespace(
                get_llm_config=lambda: SimpleNamespace(primary=primary)
            ),
        )

    def test_memory_llm_is_the_primary_endpoint(self, mock_dispatcher, monkeypatch):
        self._primary(monkeypatch, "http://cogniverse-vllm-llm-student:8000/v1")
        agent = _MemoryAgentStub()

        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert [
            (c["llm_model"], c["llm_base_url"]) for c in agent.initialize_calls
        ] == [("google/gemma-4-e4b-it", "http://cogniverse-vllm-llm-student:8000/v1")]

    def test_memory_llm_is_the_system_base_url_without_a_primary_api_base(
        self, mock_dispatcher, monkeypatch
    ):
        self._primary(monkeypatch, None)
        mock_dispatcher._config_manager.get_system_config.return_value.base_url = (
            "http://llm.internal:8000/v1"
        )
        agent = _MemoryAgentStub()

        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert [c["llm_base_url"] for c in agent.initialize_calls] == [
            "http://llm.internal:8000/v1"
        ]

    def test_no_llm_endpoint_skips_memory_init_naming_the_keys(
        self, mock_dispatcher, monkeypatch, caplog
    ):
        import logging

        self._primary(monkeypatch, None)
        mock_dispatcher._config_manager.get_system_config.return_value.base_url = ""
        agent = _MemoryAgentStub()

        with caplog.at_level(
            logging.WARNING, logger="cogniverse_runtime.agent_dispatcher"
        ):
            mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert agent.initialize_calls == []
        assert agent.set_tenant_calls == ["acme"]
        assert [
            r.getMessage()
            for r in caplog.records
            if r.name == "cogniverse_runtime.agent_dispatcher"
        ] == [
            "Failed to initialize memory for test_agent (tenant=acme): memory "
            "needs the LLM endpoint: set llm_config.primary.api_base or base_url"
        ]

    def test_sets_tenant_for_context(self, mock_dispatcher):
        """The helper must always call ``set_tenant_for_context`` so
        instructions are loaded for the right tenant even if full memory
        init is delayed or fails."""
        agent = _MemoryAgentStub()

        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert agent.set_tenant_calls == ["acme"]

    def test_honors_deps_auto_create_memory_schema_false(self, mock_dispatcher):
        """An agent whose deps set auto_create_memory_schema=False (SearchAgent)
        must init memory WITHOUT auto-deploying the schema — the flag was
        dropped and the mixin always defaulted to True."""
        from types import SimpleNamespace

        agent = _MemoryAgentStub()
        agent.deps = SimpleNamespace(auto_create_memory_schema=False)

        mock_dispatcher._init_agent_memory(agent, "search_agent", "acme")

        assert agent.initialize_calls[0]["auto_create_schema"] is False

    def test_defaults_auto_create_schema_true_without_deps_field(self, mock_dispatcher):
        """Agents whose deps carry no such field keep the auto-deploy default."""
        agent = _MemoryAgentStub()  # no deps attribute

        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        assert agent.initialize_calls[0]["auto_create_schema"] is True

    def test_no_op_for_non_mixin_agent(self, mock_dispatcher):
        """Agents that don't inherit MemoryAwareMixin (e.g., ImageSearchAgent)
        must not raise when passed to the helper."""
        agent = _NonMemoryAgent()

        # Should not raise.
        mock_dispatcher._init_agent_memory(agent, "image_search_agent", "acme")

    def test_survives_initialize_memory_exception(self, mock_dispatcher):
        """If initialize_memory raises (e.g., Vespa unreachable), the helper
        must log and continue — memory is best-effort enrichment, not a
        hard dependency."""

        class _FailingAgent(MemoryAwareMixin):
            def __init__(self):
                super().__init__()
                self.set_tenant_calls = []

            def initialize_memory(self, **kwargs):
                raise RuntimeError("vespa unreachable")

            def set_tenant_for_context(self, tenant_id):
                self.set_tenant_calls.append(tenant_id)

        agent = _FailingAgent()

        # Should NOT raise.
        mock_dispatcher._init_agent_memory(agent, "test_agent", "acme")

        # set_tenant_for_context should still have been called.
        assert agent.set_tenant_calls == ["acme"]


class _StopAfterInit(Exception):
    """Raised by the _init_agent_memory spy to abort before heavy agent work."""


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDispatchPathsWireMemory:
    """Each agent-execution path must call _init_agent_memory at runtime.
    Verified by EXECUTING the path with the call spied (it raises to abort
    before the agent actually runs), not by grepping the method source."""

    async def _capture_init_call(self, dispatcher, coro):
        seen = []

        def _spy(agent, name, tenant):
            seen.append((name, tenant))
            raise _StopAfterInit

        dispatcher._init_agent_memory = _spy
        with pytest.raises(_StopAfterInit):
            await coro
        return seen

    @staticmethod
    def _resolve_grounding(dispatcher):
        """Answer the grounding the answer paths resolve before the agent runs.

        The dispatcher's config manager is a Mock, which the grounding plan
        cannot read, and a failed plan fails the turn — so the dispatch would
        never reach _init_agent_memory, which is what these tests pin.
        """
        from cogniverse_runtime.agent_dispatcher import (
            GROUNDING_SEARCHED,
            AnswerGrounding,
        )

        async def _grounding(*args, **kwargs):
            return AnswerGrounding(hits=[], state=GROUNDING_SEARCHED)

        dispatcher._resolve_answer_search_results = _grounding

    @pytest.mark.asyncio
    async def test_coding_task_initializes_agent_memory(
        self, mock_dispatcher, monkeypatch
    ):
        from cogniverse_foundation.config.unified_config import (
            LLMEndpointConfig,
            SemanticRouterConfig,
        )

        config = MagicMock()
        config.get_llm_config.return_value.resolve.return_value = LLMEndpointConfig(
            model="openai/coding", api_base="http://127.0.0.1:29071/v1"
        )
        config.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        config.config_manager.store.get_config.return_value = None
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config", lambda **k: config
        )
        monkeypatch.setattr(
            "cogniverse_agents.coding_agent.CodingAgent", lambda *a, **k: MagicMock()
        )
        seen = await self._capture_init_call(
            mock_dispatcher, mock_dispatcher._execute_coding_task("q", "acme:prod")
        )
        assert seen == [("coding_agent", "acme:prod")]

    @pytest.mark.asyncio
    async def test_summarization_task_initializes_agent_memory(
        self, mock_dispatcher, monkeypatch
    ):
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent",
            lambda *a, **k: MagicMock(),
        )
        self._resolve_grounding(mock_dispatcher)
        seen = await self._capture_init_call(
            mock_dispatcher,
            mock_dispatcher._execute_summarization_task("q", "acme:prod", {}),
        )
        assert seen == [("summarizer_agent", "acme:prod")]

    @pytest.mark.asyncio
    async def test_detailed_report_task_initializes_agent_memory(
        self, mock_dispatcher, monkeypatch
    ):
        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent",
            lambda *a, **k: MagicMock(),
        )
        self._resolve_grounding(mock_dispatcher)
        seen = await self._capture_init_call(
            mock_dispatcher,
            mock_dispatcher._execute_detailed_report_task("q", "acme:prod"),
        )
        assert seen == [("detailed_report_agent", "acme:prod")]


@pytest.mark.unit
@pytest.mark.ci_fast
class TestGatewayAgentCaching:
    """GatewayAgent must be cached on the dispatcher (GLiNER reload is
    expensive). Verified by constructing twice and counting, not by source."""

    @pytest.mark.asyncio
    async def test_gateway_agent_constructed_once_across_requests(
        self, mock_dispatcher, monkeypatch
    ):
        count = {"n": 0}

        class _FakeGateway:
            def __init__(self, *a, **k):
                count["n"] += 1
                self.telemetry_manager = None

            def _load_artifact(self):
                pass

            def set_router(self, binding):
                self.router = binding

            def set_routes(self, route_agent, planner):
                self.route_agent = route_agent
                self.planner = planner

            async def _process_impl(self, input_data):
                return MagicMock(complexity="simple", recommended_agent="search_agent")

        monkeypatch.setattr(
            "cogniverse_agents.gateway_agent.GatewayAgent", _FakeGateway
        )
        monkeypatch.setattr(
            "cogniverse_agents.gateway_agent.GatewayDeps", lambda *a, **k: MagicMock()
        )
        monkeypatch.setattr(mock_dispatcher, "_resolve_gliner_url", lambda: None)
        monkeypatch.setattr(mock_dispatcher, "_get_rail_chains", lambda t: None)
        # The gateway build reads the tenant's sources from its servable
        # profiles, through the production ConfigManager.
        config_manager = memory_config_manager()
        config_manager.set_system_config(SystemConfig(inference_service_urls={}))
        monkeypatch.setattr(mock_dispatcher, "_config_manager", config_manager)
        # Gateway's "simple" path dispatches downstream — stub it so the test
        # stays focused on the cache, not on a real downstream agent.
        monkeypatch.setattr(
            mock_dispatcher,
            "_execute_downstream_agent",
            AsyncMock(return_value={"status": "success"}),
        )

        await mock_dispatcher._execute_gateway_task("first", {}, "acme:prod")
        await mock_dispatcher._execute_gateway_task("second", {}, "acme:prod")

        assert count["n"] == 1
        assert len(mock_dispatcher._gateway_agents) == 1
        entry = mock_dispatcher._gateway_agents.get("acme:prod")
        assert isinstance(entry.agent, _FakeGateway)


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDispatchClearsRequestTenant:
    """``dispatch()`` must clear the request-scoped tenant ContextVar when it
    finishes, so a later caller on the same context (a worker draining jobs
    sequentially, a sync caller) resolves its own binding instead of the
    previous request's."""

    def _wire(self, mock_dispatcher, execute):
        endpoint = MagicMock()
        endpoint.capabilities = ["summarization"]
        mock_dispatcher._registry.get_agent.return_value = endpoint
        mock_dispatcher._execute_summarization_task = execute
        # Keep the post-dispatch wiki auto-file out of this test's scope.
        mock_dispatcher._spawn_background = lambda coro: coro.close()

    @pytest.mark.asyncio
    async def test_clears_request_tenant_after_successful_dispatch(
        self, mock_dispatcher
    ):
        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        seen = {}

        async def execute(query, tenant_id, context=None):
            _MEMORY_TENANT_ID.set(tenant_id)
            seen["tenant"] = tenant_id
            return {"status": "ok", "answer": "fine"}

        self._wire(mock_dispatcher, execute)

        result = await mock_dispatcher.dispatch(
            "summarizer_agent", "hello", context={"tenant_id": "acme:acme"}
        )

        assert result == {"status": "ok", "answer": "fine"}
        assert seen["tenant"] == "acme:acme"
        assert _MEMORY_TENANT_ID.get() is None, (
            "request tenant leaked past dispatch completion"
        )

    @pytest.mark.asyncio
    async def test_clears_request_tenant_when_dispatch_raises(self, mock_dispatcher):
        from cogniverse_agents.memory_aware_mixin import _MEMORY_TENANT_ID

        async def execute(query, tenant_id, context=None):
            _MEMORY_TENANT_ID.set(tenant_id)
            raise RuntimeError("execution blew up mid-request")

        self._wire(mock_dispatcher, execute)

        with pytest.raises(RuntimeError, match="execution blew up mid-request"):
            await mock_dispatcher.dispatch(
                "summarizer_agent", "hello", context={"tenant_id": "acme:acme"}
            )

        assert _MEMORY_TENANT_ID.get() is None, (
            "request tenant leaked past a failed dispatch"
        )


class _SharedStreamAgent(MemoryAwareMixin):
    """One cached agent instance serving every stream of a tenant."""

    def __init__(self):
        super().__init__()
        self.a_waiting = None
        self.b_failed = None

    async def process(self, typed_input, stream=True):
        async def events():
            if typed_input == "a":
                self.a_waiting.set()
                await self.b_failed.wait()
            yield {
                "stream": typed_input,
                "memory_enabled": self.is_memory_enabled(),
                "manager": self.memory_manager,
            }

        return events()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestSharedAgentMemoryInitFailure:
    @pytest.mark.asyncio
    async def test_a_failed_init_in_one_stream_leaves_a_concurrent_stream_memory_on(
        self, mock_dispatcher, monkeypatch
    ):
        """Two streams share one cached agent. Stream A initializes memory and
        is mid-stream when stream B's memory init fails: A still has memory,
        and the shared agent keeps A's manager, because a failed init does
        not mutate the shared instance."""
        import asyncio
        import logging

        import cogniverse_agents.memory_aware_mixin as mixin_module
        from cogniverse_runtime.a2a_executor import stream_agent_events

        manager_a = MagicMock(name="manager_a")
        manager_a.memory = MagicMock()
        manager_b = MagicMock(name="manager_b")
        manager_b.memory = None
        manager_b.initialize.side_effect = RuntimeError("vespa unreachable")
        managers = iter([manager_a, manager_b])
        monkeypatch.setattr(
            mixin_module, "Mem0MemoryManager", lambda tenant_id: next(managers)
        )
        mock_dispatcher._config_manager.get_system_config.return_value.inference_service_urls = {
            "denseon": "http://denseon:8000"
        }
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **_kwargs: MagicMock(),
        )

        agent = _SharedStreamAgent()
        agent.a_waiting = asyncio.Event()
        agent.b_failed = asyncio.Event()

        async def shared_agent(agent_name, query, tenant_id, context=None):
            return agent, query

        mock_dispatcher.create_streaming_agent = shared_agent
        mock_dispatcher._bind_graph_manager = lambda _agent, _tenant: None

        async def run(stream):
            return [
                event
                async for event in stream_agent_events(
                    mock_dispatcher, "search_agent", stream, "acme:prod"
                )
            ]

        failures = []

        class _Failures(logging.Handler):
            def emit(self, record):
                if record.getMessage().startswith("Failed to initialize memory"):
                    failures.append(record.getMessage())

        handler = _Failures()
        logging.getLogger(mixin_module.__name__).addHandler(handler)
        try:
            stream_a = asyncio.create_task(run("a"))
            await asyncio.wait_for(agent.a_waiting.wait(), timeout=5)
            stream_b = await asyncio.wait_for(run("b"), timeout=5)
            assert failures == [
                "Failed to initialize memory for search_agent: vespa unreachable"
            ]
            agent.b_failed.set()
            stream_a = await asyncio.wait_for(stream_a, timeout=5)
        finally:
            logging.getLogger(mixin_module.__name__).removeHandler(handler)

        assert stream_a == [
            {"stream": "a", "memory_enabled": True, "manager": manager_a}
        ]
        assert stream_b == [
            {"stream": "b", "memory_enabled": True, "manager": manager_a}
        ]
        assert manager_b.initialize.call_count == 1
        assert agent.is_memory_enabled() is True
        assert agent.memory_manager is manager_a


class _RememberingStreamAgent(MemoryAwareMixin):
    """Queues one memory write mid-stream, once every stream has started."""

    def __init__(self, together):
        super().__init__()
        self.together = together
        self.remembered = []

    async def process(self, typed_input, stream=True):
        async def events():
            await self.together.wait()
            yield {"stream": typed_input}
            self.write_memory_in_background(self.remembered.append, typed_input)

        return events()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAStreamLearnsAsItsRequestAsks:
    @pytest.mark.asyncio
    async def test_concurrent_streams_on_one_agent_keep_their_own_learn_option(
        self, mock_dispatcher
    ):
        import asyncio

        from cogniverse_agents.background_memory_writes import (
            drain_background_memory_writes,
        )
        from cogniverse_agents.memory_aware_mixin import request_learns
        from cogniverse_runtime.a2a_executor import stream_agent_events

        agent = _RememberingStreamAgent(asyncio.Barrier(3))

        async def shared_agent(agent_name, query, tenant_id, context=None):
            return agent, query

        mock_dispatcher.create_streaming_agent = shared_agent
        mock_dispatcher._bind_graph_manager = lambda _agent, _tenant: None
        mock_dispatcher._init_agent_memory = lambda *_args, **_kwargs: None

        async def run(stream, context):
            events = [
                event
                async for event in stream_agent_events(
                    mock_dispatcher, "search_agent", stream, "acme:prod", context
                )
            ]
            return events, request_learns()

        answered = await asyncio.wait_for(
            asyncio.gather(
                run("unsaid", {}),
                run("loud", {"learn": True}),
                run("quiet", {"learn": False}),
            ),
            timeout=10,
        )

        assert answered == [
            ([{"stream": name}], True) for name in ("unsaid", "loud", "quiet")
        ]
        assert await drain_background_memory_writes(10.0) is True
        assert sorted(agent.remembered) == ["loud", "unsaid"]

    @pytest.mark.asyncio
    async def test_a_stream_whose_learn_option_is_not_a_boolean_is_refused(
        self, mock_dispatcher
    ):
        from cogniverse_runtime.a2a_executor import stream_agent_events

        with pytest.raises(ValueError) as refused:
            await anext(
                stream_agent_events(
                    mock_dispatcher, "search_agent", "q", "acme:prod", {"learn": 0}
                )
            )

        assert str(refused.value) == "context['learn'] must be true or false, got 0"
