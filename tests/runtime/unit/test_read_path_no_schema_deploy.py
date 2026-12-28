"""Read-only routes must never deploy/redeploy schemas.

Deploying a tenant schema triggers a Vespa global app-redeploy that
reconfigures the content cluster and can drop documents another process
just fed but Vespa hasn't flushed — so a read that redeploys silently
loses the very rows it was asked to return. The reconcile / audit /
citation / summarize / traverse / promote / restore / pin routes are
read paths; their lazy init MUST pass ``auto_create_schema=False`` (Mem0)
and ``deploy=False`` (graph). These tests pin that wiring so a future
change can't re-enable deploy-on-read.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

from cogniverse_core.memory.manager import Mem0MemoryManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime import memory_init
from cogniverse_runtime.routers import graph as graph_router


class _FakeMgr:
    def __init__(self):
        self.memory = None
        self.init_kwargs = None

    def initialize(self, **kwargs):
        self.init_kwargs = kwargs
        self.memory = object()


class _FakeConfigManager:
    def get_system_config(self):
        return SystemConfig(
            backend_url="http://vespa",
            backend_port=8080,
            inference_service_urls={"vllm_omni_embed": "http://omni:8000/v1"},
        )


@pytest.fixture
def _stub_get_config(monkeypatch):
    monkeypatch.setattr(
        memory_init,
        "get_config",
        lambda tenant_id, config_manager: {
            "llm_config": {"primary": {"model": "openai/m", "api_base": "http://lm/v1"}}
        },
    )


def test_lazy_init_read_path_disables_auto_create(_stub_get_config):
    mgr = _FakeMgr()
    ok = memory_init.lazy_init_memory(
        mgr, "acme:prod", _FakeConfigManager(), auto_create_schema=False
    )
    assert ok is True
    assert mgr.init_kwargs["auto_create_schema"] is False


def test_lazy_init_raises_actionable_error_when_the_text_embedder_is_missing(
    monkeypatch,
):
    class _NoTextEmbedderConfigManager:
        def get_system_config(self):
            return SystemConfig(
                backend_url="http://vespa",
                backend_port=8080,
                inference_service_urls={},
            )

    monkeypatch.setattr(
        memory_init,
        "get_config",
        lambda tenant_id, config_manager: {
            "llm_config": {
                "primary": {
                    "model": "openai/m",
                    "api_base": "http://lm/v1",
                }
            }
        },
    )

    mgr = _FakeMgr()
    with pytest.raises(RuntimeError) as failure:
        memory_init.lazy_init_memory(
            mgr, "acme:prod", _NoTextEmbedderConfigManager(), auto_create_schema=False
        )

    assert str(failure.value) == (
        "Failed to lazy-init Mem0 for tenant acme:prod: google/embeddinggemma-2 "
        "embeds text and is served by the 'vllm_omni_embed' inference service, "
        "which is not deployed. Available: []"
    )


def test_lazy_init_uses_the_primary_api_base(_stub_get_config, monkeypatch):
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    mgr = _FakeMgr()

    memory_init.lazy_init_memory(mgr, "acme:prod", _FakeConfigManager())

    assert (mgr.init_kwargs["llm_model"], mgr.init_kwargs["llm_base_url"]) == (
        "m",
        "http://lm/v1",
    )


def test_lazy_init_without_an_llm_endpoint_raises_naming_the_key(monkeypatch):
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    monkeypatch.setattr(
        memory_init,
        "get_config",
        lambda tenant_id, config_manager: {
            "llm_config": {"primary": {"model": "openai/m"}}
        },
    )
    mgr = _FakeMgr()

    with pytest.raises(RuntimeError) as excinfo:
        memory_init.lazy_init_memory(mgr, "acme:prod", _FakeConfigManager())

    assert str(excinfo.value) == (
        "Failed to lazy-init Mem0 for tenant acme:prod: Mem0 lazy-init needs "
        "the LLM endpoint: set llm_config.primary.api_base or LLM_ENDPOINT"
    )
    assert mgr.init_kwargs is None


def test_lazy_init_defaults_to_auto_create_for_write_paths(_stub_get_config):
    mgr = _FakeMgr()
    memory_init.lazy_init_memory(mgr, "acme:prod", _FakeConfigManager())
    assert mgr.init_kwargs["auto_create_schema"] is True


@pytest.fixture
def _restore_graph_factory():
    saved = graph_router._graph_manager_factory
    yield
    graph_router._graph_manager_factory = saved


def test_get_graph_manager_read_path_passes_deploy_false(_restore_graph_factory):
    captured = []
    graph_router.set_graph_manager_factory(
        lambda tid, deploy=True: captured.append(deploy) or object()
    )
    graph_router.get_graph_manager("acme:prod", deploy=False)
    assert captured == [False]


def test_get_graph_manager_defaults_to_deploy_true(_restore_graph_factory):
    captured = []
    graph_router.set_graph_manager_factory(
        lambda tid, deploy=True: captured.append(deploy) or object()
    )
    graph_router.get_graph_manager("acme:prod")
    assert captured == [True]


class _FakeGraphMgr:
    def search_nodes(self, q, top_k=10):
        return []

    def get_neighbors(self, node, depth=1):
        return {"node_id": "n", "name": node, "out_edges": [], "in_edges": []}

    def get_path(self, source, target, max_depth=4):
        return []

    def get_stats(self):
        return {"node_count": 0, "edge_count": 0, "top_nodes": []}

    def upsert(self, result):
        return {"nodes_upserted": 1, "edges_upserted": 0, "failed_ids": []}


@pytest.fixture
def _capture_deploy(monkeypatch, _restore_graph_factory):
    captured = []

    def _factory(tenant_id, deploy=True):
        captured.append(deploy)
        return _FakeGraphMgr()

    graph_router.set_graph_manager_factory(_factory)

    async def _noop(tenant_id):
        return None

    monkeypatch.setattr(
        "cogniverse_runtime.admin.tenant_manager.assert_tenant_exists", _noop
    )
    return captured


@pytest.mark.asyncio
async def test_graph_read_routes_pass_deploy_false(_capture_deploy):
    # Each read route must resolve the manager with deploy=False so a GET can't
    # trigger a schema redeploy. The prior pin only covered the helper's flag
    # forwarding, not that the routes actually pass it.
    await graph_router.search_nodes(tenant_id="acme:acme", q="x", top_k=5)
    await graph_router.get_neighbors(tenant_id="acme:acme", node="n", depth=1)
    await graph_router.get_path(
        tenant_id="acme:acme", source="a", target="b", max_depth=4
    )
    await graph_router.get_stats(tenant_id="acme:acme")

    assert _capture_deploy == [False, False, False, False]


@pytest.mark.asyncio
async def test_graph_upsert_route_passes_deploy_true(_capture_deploy):
    from cogniverse_runtime.routers.graph import NodeDoc, UpsertRequest

    await graph_router.upsert(
        UpsertRequest(
            tenant_id="acme:acme", source_doc_id="d1", nodes=[NodeDoc(name="x")]
        )
    )
    assert _capture_deploy == [True]


TENANT = "acme:prod"
STORED = [{"id": "m1", "memory": "kept"}]


@pytest.fixture
def store_builds(_stub_get_config, monkeypatch):
    """The manager's store build, replaced by one that records its settings
    and leaves the manager as a real build does, holding a store."""
    builds: list = []
    store = MagicMock()
    store.get_all.return_value = {"results": list(STORED)}
    backend = MagicMock()
    backend.schema_exists.return_value = True

    def build(self, **settings):
        builds.append(settings)
        self.config = {"vector_store": {"config": {"profile": "agent_memories"}}}
        self._resolve_backend = lambda: backend
        self._knowledge_registry = settings["knowledge_registry"]
        self._init_fingerprint = settings["fingerprint"]
        self.memory = store

    monkeypatch.setattr(Mem0MemoryManager, "_build_and_store_memory", build)
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("VESPA_CONFIG_PORT", raising=False)
    Mem0MemoryManager._instances.clear()
    yield builds, store
    Mem0MemoryManager._instances.clear()


def test_tenant_memory_builds_the_store_once_and_proves_it_answers(store_builds):
    builds, store = store_builds
    registry = object()

    first = memory_init.tenant_memory(TENANT, _FakeConfigManager(), registry)
    second = memory_init.tenant_memory(TENANT, _FakeConfigManager(), registry)

    assert first is second is Mem0MemoryManager(TENANT)
    assert first.get_all_memories(tenant_id=TENANT, agent_name="a") == STORED
    assert [
        (b["backend_host"], b["backend_port"], b["auto_create_schema"]) for b in builds
    ] == [("http://vespa", 8080, False)]
    assert builds[0]["knowledge_registry"] is registry
    assert [call.kwargs for call in store.get_all.call_args_list] == [
        {
            "user_id": TENANT,
            "agent_id": memory_init.STORE_PROBE_NAME,
            "filters": None,
            "limit": 1,
        },
        {"user_id": TENANT, "agent_id": "a", "filters": None, "limit": 100},
    ]


def test_tenant_memory_builds_the_store_again_after_an_eviction(store_builds):
    builds, _store = store_builds
    evicted = memory_init.tenant_memory(TENANT, _FakeConfigManager())

    Mem0MemoryManager._instances.clear()
    current = memory_init.tenant_memory(TENANT, _FakeConfigManager())

    assert current is not evicted
    assert current is Mem0MemoryManager(TENANT)
    assert current.get_all_memories(tenant_id=TENANT, agent_name="a") == STORED
    assert len(builds) == 2


def test_readers_after_an_eviction_build_the_store_once(store_builds, monkeypatch):
    """Eight readers ask for the tenant's manager together once the registry
    has evicted it: one store is built and all eight read through it."""
    builds, _store = store_builds
    memory_init.tenant_memory(TENANT, _FakeConfigManager())
    Mem0MemoryManager._instances.clear()
    builds.clear()
    readers = 8
    together = threading.Barrier(readers, timeout=30)
    building = threading.Event()
    build = Mem0MemoryManager._build_and_store_memory

    def slow_build(self, **settings):
        building.set()
        # Hold the build open until every other reader is waiting on it.
        threading.Event().wait(0.3)
        build(self, **settings)

    monkeypatch.setattr(Mem0MemoryManager, "_build_and_store_memory", slow_build)

    def read():
        together.wait()
        manager = memory_init.tenant_memory(TENANT, _FakeConfigManager())
        return manager, manager.get_all_memories(tenant_id=TENANT, agent_name="a")

    with ThreadPoolExecutor(max_workers=readers) as pool:
        answers = [
            future.result(timeout=60)
            for future in [pool.submit(read) for _ in range(readers)]
        ]

    assert building.is_set()
    assert len(builds) == 1
    assert [rows for _, rows in answers] == [STORED] * readers
    assert {id(manager) for manager, _ in answers} == {id(Mem0MemoryManager(TENANT))}


def test_a_store_that_cannot_be_built_raises_naming_tenant_and_endpoint(
    _stub_get_config, monkeypatch
):
    def refused(self, **settings):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(Mem0MemoryManager, "_build_and_store_memory", refused)
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    Mem0MemoryManager._instances.clear()

    with pytest.raises(memory_init.TenantMemoryUnavailableError) as raised:
        memory_init.tenant_memory(TENANT, _FakeConfigManager())

    assert str(raised.value) == (
        "The memory store of tenant acme:prod at http://vespa:8080 is "
        "unavailable: Failed to lazy-init Mem0 for tenant acme:prod: "
        "connection refused"
    )
    assert Mem0MemoryManager(TENANT).holds_store() is False
    Mem0MemoryManager._instances.clear()


def test_a_built_store_that_does_not_answer_raises_naming_tenant_and_endpoint(
    store_builds,
):
    _builds, store = store_builds
    store.get_all.side_effect = ConnectionError("no route to host")

    with pytest.raises(memory_init.TenantMemoryUnavailableError) as raised:
        memory_init.tenant_memory(TENANT, _FakeConfigManager())

    assert str(raised.value) == (
        "The memory store of tenant acme:prod at http://vespa:8080 is "
        "unavailable: no route to host"
    )
    assert type(raised.value.__cause__) is ConnectionError


def test_linked_chats_are_read_after_the_system_store_is_evicted(
    store_builds, monkeypatch
):
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_runtime.routers import admin as admin_router

    builds, store = store_builds
    store.get_all.return_value = {
        "results": [
            {
                "id": "u1",
                "memory": "user mapping",
                "metadata": {
                    "type": "user_mapping",
                    "platform": "telegram",
                    "tenant_id": "acme:prod",
                    "external_user_id": "4242",
                },
            },
            {
                "id": "u2",
                "memory": "user mapping",
                "metadata": {
                    "type": "user_mapping",
                    "platform": "telegram",
                    "tenant_id": "other:prod",
                    "external_user_id": "77",
                },
            },
        ]
    }
    monkeypatch.setattr(
        "cogniverse_runtime.routers.tenant._require_config_manager",
        lambda: _FakeConfigManager(),
    )

    assert admin_router._resolve_telegram_chat_ids("acme:prod") == ["4242"]
    Mem0MemoryManager._instances.clear()
    assert admin_router._resolve_telegram_chat_ids("acme:prod") == ["4242"]

    assert [b["auto_create_schema"] for b in builds] == [False, False]
    assert Mem0MemoryManager(SYSTEM_TENANT_ID).holds_store() is True


def test_linked_chats_fail_when_the_system_store_cannot_be_built(
    _stub_get_config, monkeypatch
):
    from cogniverse_runtime.routers import admin as admin_router

    def refused(self, **settings):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(Mem0MemoryManager, "_build_and_store_memory", refused)
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    monkeypatch.setattr(
        "cogniverse_runtime.routers.tenant._require_config_manager",
        lambda: _FakeConfigManager(),
    )
    Mem0MemoryManager._instances.clear()

    with pytest.raises(memory_init.TenantMemoryUnavailableError) as raised:
        admin_router._resolve_telegram_chat_ids("acme:prod")

    assert str(raised.value) == (
        "The memory store of tenant __system__ at http://vespa:8080 is "
        "unavailable: Failed to lazy-init Mem0 for tenant __system__: "
        "connection refused"
    )
    Mem0MemoryManager._instances.clear()
