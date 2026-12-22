"""Per-tenant runtime caches are bounded and evicted on tenant delete.

Three long-lived per-tenant caches — the dispatcher's gateway agents, the
graph-manager factory, and the per-tenant ArtifactManager factory — held a
plain dict entry per tenant forever. Each is a registered TenantLRUCache
now: the LRU bound caps the working set, and delete_tenant_internal drops
the deleted tenant's entries from every registered cache.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cogniverse_core.agents.base import ConfigManagerAware
from cogniverse_foundation.caching import (
    TenantLRUCache,
    evict_tenant_from_registered_caches,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture
def gateway_dispatcher(monkeypatch):
    """A fully constructed AgentDispatcher with a stubbed GatewayAgent."""
    import cogniverse_agents.gateway_agent as gw
    import cogniverse_foundation.telemetry.manager as tm_mod
    from cogniverse_foundation.config.unified_config import SystemConfig
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher
    from tests.utils.stub_search import memory_config_manager

    monkeypatch.setattr(
        tm_mod,
        "get_telemetry_manager",
        lambda *a, **k: SimpleNamespace(name="tm"),
        raising=True,
    )

    def _init(self, deps=None, **k):
        self.deps = deps

    monkeypatch.setattr(gw.GatewayAgent, "__init__", _init)
    monkeypatch.setattr(
        gw.GatewayAgent, "_load_artifact", lambda self: None, raising=False
    )

    # The production ConfigManager over an in-memory store: default routing
    # configs and no servable profiles, which the gateway build reads.
    config_manager = memory_config_manager()
    config_manager.set_system_config(SystemConfig(inference_service_urls={}))
    return AgentDispatcher(
        agent_registry=SimpleNamespace(),
        config_manager=config_manager,
        schema_loader=SimpleNamespace(),
    )


class TestGatewayAgentCache:
    @pytest.mark.asyncio
    async def test_tenant_delete_evicts_only_that_tenants_gateway(
        self, gateway_dispatcher
    ):
        d = gateway_dispatcher
        agent_a = await d._get_or_build_gateway_agent("gwevict:a")
        agent_b = await d._get_or_build_gateway_agent("gwevict:b")

        evict_tenant_from_registered_caches("gwevict:a")

        assert "gwevict:a" not in d._gateway_agents
        assert "gwevict:b" in d._gateway_agents
        rebuilt = await d._get_or_build_gateway_agent("gwevict:a")
        assert rebuilt is not agent_a
        assert await d._get_or_build_gateway_agent("gwevict:b") is agent_b

    @pytest.mark.asyncio
    async def test_gateway_cache_is_lru_bounded_at_the_module_capacity(
        self, gateway_dispatcher
    ):
        from cogniverse_runtime.agent_dispatcher import GATEWAY_AGENT_CACHE_CAPACITY

        d = gateway_dispatcher
        assert GATEWAY_AGENT_CACHE_CAPACITY == 64
        assert d._gateway_agents.capacity == GATEWAY_AGENT_CACHE_CAPACITY

        for i in range(GATEWAY_AGENT_CACHE_CAPACITY + 1):
            await d._get_or_build_gateway_agent(f"gwbound:t{i}")

        assert len(d._gateway_agents) == GATEWAY_AGENT_CACHE_CAPACITY
        assert "gwbound:t0" not in d._gateway_agents
        assert "gwbound:t1" in d._gateway_agents
        assert f"gwbound:t{GATEWAY_AGENT_CACHE_CAPACITY}" in d._gateway_agents


class _StubGenericDeps:
    """Minimal Deps stand-in: the dispatcher only reads ``model_fields``."""

    model_fields: dict = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _StubGenericAgent(ConfigManagerAware):
    def __init__(self, deps=None, **kwargs):
        self.deps = deps
        self.telemetry_manager = None
        self._config_manager = None


@pytest.fixture
def generic_dispatcher(monkeypatch):
    """AgentDispatcher whose generic-agent build path runs without infra."""
    import cogniverse_foundation.telemetry.manager as tm_mod
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher

    monkeypatch.setattr(
        tm_mod,
        "get_telemetry_manager",
        lambda *a, **k: SimpleNamespace(name="tm"),
        raising=True,
    )
    d = AgentDispatcher(
        agent_registry=SimpleNamespace(),
        config_manager=SimpleNamespace(),
        schema_loader=SimpleNamespace(),
    )
    monkeypatch.setattr(d, "_resolve_gliner_url", lambda: None)
    return d


class TestGenericAgentCache:
    @pytest.mark.asyncio
    async def test_tenant_delete_evicts_only_that_tenants_generic_agents(
        self, generic_dispatcher
    ):
        d = generic_dispatcher
        agent_a = await d._get_or_build_generic_agent(
            "ent", "genevict:a", _StubGenericAgent, _StubGenericDeps
        )
        await d._get_or_build_generic_agent(
            "qenh", "genevict:a", _StubGenericAgent, _StubGenericDeps
        )
        agent_b = await d._get_or_build_generic_agent(
            "ent", "genevict:b", _StubGenericAgent, _StubGenericDeps
        )

        # Tenant a holds a two-agent dict; the delete drops the whole dict.
        assert set(d._generic_agents.get("genevict:a").keys()) == {"ent", "qenh"}

        evict_tenant_from_registered_caches("genevict:a")

        assert "genevict:a" not in d._generic_agents
        assert "genevict:b" in d._generic_agents
        rebuilt = await d._get_or_build_generic_agent(
            "ent", "genevict:a", _StubGenericAgent, _StubGenericDeps
        )
        assert rebuilt is not agent_a
        assert (
            await d._get_or_build_generic_agent(
                "ent", "genevict:b", _StubGenericAgent, _StubGenericDeps
            )
            is agent_b
        )

    @pytest.mark.asyncio
    async def test_generic_cache_is_lru_bounded_at_the_module_capacity(
        self, generic_dispatcher
    ):
        from cogniverse_runtime.agent_dispatcher import GENERIC_AGENT_CACHE_CAPACITY

        d = generic_dispatcher
        assert GENERIC_AGENT_CACHE_CAPACITY == 64
        assert d._generic_agents.capacity == GENERIC_AGENT_CACHE_CAPACITY

        for i in range(GENERIC_AGENT_CACHE_CAPACITY + 1):
            await d._get_or_build_generic_agent(
                "ent", f"genbound:t{i}", _StubGenericAgent, _StubGenericDeps
            )

        assert len(d._generic_agents) == GENERIC_AGENT_CACHE_CAPACITY
        assert "genbound:t0" not in d._generic_agents
        assert "genbound:t1" in d._generic_agents
        assert f"genbound:t{GENERIC_AGENT_CACHE_CAPACITY}" in d._generic_agents


class _StubGraphManager:
    def __init__(self, backend=None, tenant_id=None, schema_name=None, **kwargs):
        self.tenant_id = tenant_id
        self.schema_name = schema_name
        self.gliner_inference_url = kwargs.get("gliner_inference_url")


def _graph_factory():
    import cogniverse_runtime.main as main

    backend = MagicMock()
    backend.get_tenant_schema_name.side_effect = lambda tid, base: (
        f"{base}_{tid.replace(':', '_')}"
    )
    config_manager = SimpleNamespace(
        get_system_config=lambda: SimpleNamespace(
            inference_service_urls={
                "vllm_omni_embed": "http://omni:9000",
                "gliner": "http://gliner:8000",
            },
            embedding_model="google/embeddinggemma-2",
        )
    )
    with patch("cogniverse_agents.graph.graph_manager.GraphManager", _StubGraphManager):
        factory = main._build_graph_manager_factory(backend, config_manager)
    return factory


class TestGraphManagerCache:
    @pytest.mark.parametrize(
        "build_factory",
        [
            pytest.param(
                lambda: (
                    __import__(
                        "cogniverse_runtime.main",
                        fromlist=["_build_graph_manager_factory"],
                    )._build_graph_manager_factory
                ),
                id="api-runtime",
            ),
        ],
    )
    def test_graph_factory_injects_the_validated_gliner_endpoint(self, build_factory):
        backend = MagicMock()
        backend.get_tenant_schema_name.return_value = "knowledge_graph_acme_graph"
        config_manager = SimpleNamespace(
            get_system_config=lambda: SimpleNamespace(
                inference_service_urls={
                    "vllm_omni_embed": "http://omni.internal:9000",
                    "gliner": "http://gliner.internal:8000",
                },
                embedding_model="google/embeddinggemma-2",
            )
        )
        with patch(
            "cogniverse_agents.graph.graph_manager.GraphManager", _StubGraphManager
        ):
            factory = build_factory()(backend, config_manager)
            manager = factory("acme:graph")

        assert manager.tenant_id == "acme:graph"
        assert manager.gliner_inference_url == "http://gliner.internal:8000"

    @pytest.mark.parametrize(
        "build_factory",
        [
            pytest.param(
                lambda: (
                    __import__(
                        "cogniverse_runtime.main",
                        fromlist=["_build_graph_manager_factory"],
                    )._build_graph_manager_factory
                ),
                id="api-runtime",
            ),
        ],
    )
    def test_graph_factory_rejects_missing_gliner_before_manager_build(
        self, build_factory
    ):
        backend = MagicMock()
        config_manager = SimpleNamespace(
            get_system_config=lambda: SimpleNamespace(
                inference_service_urls={
                    "vllm_omni_embed": "http://omni.internal:9000",
                },
                embedding_model="google/embeddinggemma-2",
            )
        )
        manager_type = MagicMock(side_effect=_StubGraphManager)
        with patch("cogniverse_agents.graph.graph_manager.GraphManager", manager_type):
            factory = build_factory()(backend, config_manager)
            with pytest.raises(
                RuntimeError,
                match="knowledge_graph requires gliner in INFERENCE_SERVICE_URLS",
            ):
                factory("acme:graph")
        manager_type.assert_not_called()

    def test_tenant_delete_evicts_only_that_tenants_graph_manager(self):
        factory = _graph_factory()
        mgr_a = factory("graphevict:a")
        mgr_b = factory("graphevict:b")
        assert factory("graphevict:a") is mgr_a

        evict_tenant_from_registered_caches("graphevict:a")

        assert factory("graphevict:a") is not mgr_a
        assert factory("graphevict:b") is mgr_b

    def test_graph_cache_is_lru_bounded_at_the_module_capacity(self):
        import cogniverse_runtime.main as main

        assert main.GRAPH_MANAGER_CACHE_CAPACITY == 64
        factory = _graph_factory()

        first = factory("graphbound:t0")
        for i in range(1, main.GRAPH_MANAGER_CACHE_CAPACITY + 1):
            factory(f"graphbound:t{i}")

        last = factory(f"graphbound:t{main.GRAPH_MANAGER_CACHE_CAPACITY}")
        assert factory("graphbound:t0") is not first  # oldest was evicted
        assert factory(f"graphbound:t{main.GRAPH_MANAGER_CACHE_CAPACITY}") is last


class _StubArtifactManager:
    def __init__(self, provider, tenant_id):
        self.provider = provider
        self.tenant_id = tenant_id


def _artifact_factory():
    from cogniverse_runtime.routers import agents as agents_router

    tm = SimpleNamespace(get_provider=lambda tenant_id: SimpleNamespace(t=tenant_id))
    with (
        patch(
            "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
            return_value=tm,
        ),
        patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
            _StubArtifactManager,
        ),
    ):
        return agents_router._build_artifact_manager_factory()


class TestArtifactManagerCache:
    def test_tenant_delete_evicts_only_that_tenants_artifact_manager(self):
        factory = _artifact_factory()
        am_a = factory("amevict:a")
        am_b = factory("amevict:b")
        assert factory("amevict:a") is am_a

        evict_tenant_from_registered_caches("amevict:a")

        assert factory("amevict:a") is not am_a
        assert factory("amevict:b") is am_b

    def test_artifact_cache_is_lru_bounded_at_the_module_capacity(self):
        from cogniverse_runtime.routers import agents as agents_router

        assert agents_router.ARTIFACT_MANAGER_CACHE_CAPACITY == 64
        factory = _artifact_factory()

        first = factory("ambound:t0")
        for i in range(1, agents_router.ARTIFACT_MANAGER_CACHE_CAPACITY + 1):
            factory(f"ambound:t{i}")

        assert factory("ambound:t0") is not first  # oldest was evicted


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_delete_tenant_internal_evicts_registered_tenant_caches(monkeypatch):
    """The tenant-delete path drops the deleted tenant from every registered
    per-tenant cache, not just the existence cache."""
    from cogniverse_foundation.caching import register_tenant_cache
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager.delete_tenant_schemas.return_value = []
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _org(_org_id):
        return None

    async def _remaining(_org_id):
        return [MagicMock()]

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)

    cache: TenantLRUCache[str] = register_tenant_cache(TenantLRUCache(capacity=4))
    cache.set("delwire:a", "gateway-agent-a")
    cache.set("delwire:b", "gateway-agent-b")

    result = await tm.delete_tenant_internal("delwire:a")

    assert result["status"] == "deleted"
    assert "delwire:a" not in cache
    assert cache.get("delwire:b") == "gateway-agent-b"


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_delete_tenant_internal_cancels_the_tenants_queued_memory_writes(
    monkeypatch,
):
    """A deleted tenant's queued background memory writes never run; another
    tenant's still land."""
    import threading

    from cogniverse_agents.background_memory_writes import (
        MEMORY_WRITE_CONCURRENCY,
        drain_background_memory_writes,
        get_background_memory_writer,
    )
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager.delete_tenant_schemas.return_value = []
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _org(_org_id):
        return None

    async def _remaining(_org_id):
        return [MagicMock()]

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)

    writer = get_background_memory_writer()
    release = threading.Event()
    landed: list[str] = []
    for _ in range(MEMORY_WRITE_CONCURRENCY):
        writer.submit(lambda: release.wait(10), tenant_id="other", agent_name="x")
    writer.submit(
        lambda: landed.append("delwire:a"), tenant_id="delwire:a", agent_name="a"
    )
    writer.submit(
        lambda: landed.append("delwire:b"), tenant_id="delwire:b", agent_name="b"
    )

    try:
        result = await tm.delete_tenant_internal("delwire:a")
    finally:
        release.set()
    assert await drain_background_memory_writes(10.0) is True

    assert result["status"] == "deleted"
    assert landed == ["delwire:b"]


class TestGraphManagerSingleColdBuild:
    def _race_factory(self, build_factory):
        """Drive ``build_factory(resolver, config_manager) -> factory`` with 4
        concurrent first-touches for one fresh tenant; return (deploys, builds,
        results). The cold build must funnel through a single deploy + a single
        GraphManager construction, with every caller sharing that instance."""
        import threading
        import time

        deploys: list = []
        builds: list = []

        backend = MagicMock()
        backend.get_tenant_schema_name.side_effect = lambda tid, base: (
            f"{base}_{tid.replace(':', '_')}"
        )

        def _deploy(**kwargs):
            deploys.append(kwargs["tenant_id"])
            time.sleep(0.05)

        backend.schema_registry.deploy_schema.side_effect = _deploy
        config_manager = SimpleNamespace(
            get_system_config=lambda: SimpleNamespace(
                inference_service_urls={
                    "vllm_omni_embed": "http://omni:9000",
                    "gliner": "http://gliner:8000",
                },
                embedding_model="google/embeddinggemma-2",
            )
        )

        class _CountingStub(_StubGraphManager):
            def __init__(self, **kwargs):
                builds.append(kwargs.get("tenant_id"))
                super().__init__(**kwargs)

        with patch("cogniverse_agents.graph.graph_manager.GraphManager", _CountingStub):
            factory = build_factory(lambda: backend, config_manager)

        start = threading.Barrier(4)
        results: list = []
        lock = threading.Lock()

        def _touch():
            start.wait(timeout=5)
            mgr = factory("coldrace:a")
            with lock:
                results.append(mgr)

        threads = [threading.Thread(target=_touch) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        return deploys, builds, results

    def test_runtime_factory_concurrent_first_touch_builds_once(self):
        import cogniverse_runtime.main as main

        deploys, builds, results = self._race_factory(main._build_graph_manager_factory)
        assert deploys == ["coldrace:a"], f"deploy_schema ran {len(deploys)}x"
        assert builds == ["coldrace:a"], f"GraphManager built {len(builds)}x"
        assert len(results) == 4
        assert all(r is results[0] for r in results)

    def test_worker_factory_concurrent_first_touch_builds_once(self):
        from cogniverse_runtime.ingestion_worker import worker

        deploys, builds, results = self._race_factory(
            worker._build_worker_graph_factory
        )
        assert deploys == ["coldrace:a"], f"deploy_schema ran {len(deploys)}x"
        assert builds == ["coldrace:a"], f"GraphManager built {len(builds)}x"
        assert len(results) == 4
        assert all(r is results[0] for r in results)


class TestWorkerGraphManagerAfterSchemaDrop:
    """The ingestion worker does not receive tenant deletes: its cached
    GraphManager is reused only while the tenant's registry row says the
    knowledge_graph schema is deployed."""

    @staticmethod
    def _factory(deployed: list):
        from cogniverse_runtime.ingestion_worker import worker

        deploys: list = []
        builds: list = []
        backend = MagicMock()
        backend.get_tenant_schema_name.side_effect = lambda tid, base: (
            f"{base}_{tid.replace(':', '_')}"
        )

        def _deploy(**kwargs):
            deploys.append(kwargs["tenant_id"])
            deployed[0] = True

        def _exists(tenant_id, base):
            if isinstance(deployed[0], Exception):
                raise deployed[0]
            return deployed[0]

        backend.schema_registry.deploy_schema.side_effect = _deploy
        backend.schema_registry.schema_exists.side_effect = _exists
        config_manager = SimpleNamespace(
            get_system_config=lambda: SimpleNamespace(
                inference_service_urls={
                    "vllm_omni_embed": "http://omni:9000",
                    "gliner": "http://gliner:8000",
                },
                embedding_model="google/embeddinggemma-2",
            )
        )

        class _CountingStub(_StubGraphManager):
            def __init__(self, **kwargs):
                builds.append(kwargs.get("tenant_id"))
                super().__init__(**kwargs)

        with patch("cogniverse_agents.graph.graph_manager.GraphManager", _CountingStub):
            factory = worker._build_worker_graph_factory(
                lambda: backend, config_manager
            )
        return factory, deploys, builds

    def test_concurrent_writers_after_a_drop_rebuild_and_redeploy_once(self):
        import threading

        deployed = [False]
        factory, deploys, builds = self._factory(deployed)
        first = factory("drop:a")
        deployed[0] = False
        start = threading.Barrier(6)
        results: list = []
        lock = threading.Lock()

        def _touch():
            start.wait(timeout=5)
            manager = factory("drop:a")
            with lock:
                results.append(manager)

        threads = [threading.Thread(target=_touch) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert (deploys, builds) == (["drop:a"] * 2, ["drop:a"] * 2)
        assert [manager is results[0] for manager in results] == [True] * 6
        assert results[0] is not first
        assert factory("drop:a") is results[0]

    def test_a_registry_outage_raises_instead_of_reusing_the_manager(self):
        deployed = [False]
        factory, deploys, builds = self._factory(deployed)
        factory("drop:b")
        deployed[0] = ConnectionError("config store down")

        with pytest.raises(ConnectionError, match="config store down"):
            factory("drop:b")

        assert (deploys, builds) == (["drop:b"], ["drop:b"])
