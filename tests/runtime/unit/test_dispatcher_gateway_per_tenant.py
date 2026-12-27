"""The GatewayAgent's routing thresholds are per-tenant, so the dispatcher
must build one instance per tenant, not share a single instance.

The gateway's ``fast_path_confidence_threshold`` / ``gliner_threshold`` are
loaded per tenant from the artifact store into ``deps``. A single shared
instance baked in whichever tenant hit it first and served every other
tenant those thresholds; the streaming path built its own instance and never
loaded the artifact at all. Both paths now resolve through
``_get_or_build_gateway_agent`` which caches per tenant, loads on build, and
re-loads the artifact on cache hits once the reload interval elapses so a
warm pod serves recalibrated thresholds without a restart.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.utils.stub_search import memory_config_manager

# Per-tenant thresholds the fake artifact store hands back.
_TENANT_THRESHOLD = {"acme:acme": 0.11, "globex:globex": 0.87}


@pytest.fixture
def dispatcher(monkeypatch):
    import cogniverse_agents.gateway_agent as gw
    import cogniverse_foundation.telemetry.manager as tm_mod

    sentinel_tm = SimpleNamespace(name="telemetry-manager")
    monkeypatch.setattr(
        tm_mod, "get_telemetry_manager", lambda *a, **k: sentinel_tm, raising=True
    )

    def _init(self, deps=None, **k):
        self.deps = deps

    def _load(self):
        # Real _load_artifact reads gateway_thresholds for _artifact_tenant_id;
        # here it applies the per-tenant value so the instance is distinguishable.
        self.deps.fast_path_confidence_threshold = _TENANT_THRESHOLD[
            self._artifact_tenant_id
        ]

    monkeypatch.setattr(gw.GatewayAgent, "__init__", _init)
    monkeypatch.setattr(gw.GatewayAgent, "_load_artifact", _load, raising=False)

    d = object.__new__(AgentDispatcher)
    d._resolve_gliner_url = lambda *a, **k: None
    # The production ConfigManager over an in-memory store: default routing
    # configs (their GLiNER defaults match GatewayDeps, so seeding leaves these
    # tenants' behavior unchanged) and no servable profiles; a test may store
    # a tenant's routing config.
    d._config_manager = memory_config_manager()
    d._config_manager.set_system_config(SystemConfig(inference_service_urls={}))
    return d, sentinel_tm


@pytest.mark.asyncio
async def test_each_tenant_gets_its_own_gateway_with_its_own_thresholds(dispatcher):
    d, _ = dispatcher

    acme = await d._get_or_build_gateway_agent("acme:acme")
    globex = await d._get_or_build_gateway_agent("globex:globex")

    assert acme is not globex
    assert acme._artifact_tenant_id == "acme:acme"
    assert globex._artifact_tenant_id == "globex:globex"
    assert acme.deps.fast_path_confidence_threshold == 0.11
    assert globex.deps.fast_path_confidence_threshold == 0.87


@pytest.mark.asyncio
async def test_gateway_seeds_gliner_config_from_routing_config(dispatcher):
    """The tenant's RoutingConfigUnified GLiNER model, threshold and device
    reach the live GatewayDeps; its fast-path threshold is replaced by the
    tenant's artifact."""
    from cogniverse_foundation.config.unified_config import RoutingConfigUnified

    d, _ = dispatcher
    d._config_manager.set_routing_config(
        RoutingConfigUnified(
            tenant_id="acme:acme",
            gliner_model="acme/custom-gliner",
            gliner_threshold=0.55,
            gliner_device="cuda",
            fast_path_confidence_threshold=0.65,
        ),
        tenant_id="acme:acme",
    )

    agent = await d._get_or_build_gateway_agent("acme:acme")

    assert agent.deps.gliner_model_name == "acme/custom-gliner"
    assert agent.deps.gliner_threshold == 0.55
    assert agent.deps.gliner_device == "cuda"
    assert agent.deps.fast_path_confidence_threshold == _TENANT_THRESHOLD["acme:acme"]


@pytest.mark.asyncio
async def test_fast_path_threshold_seeded_from_config_without_artifact(
    dispatcher,
    monkeypatch,
):
    """With no optimization artifact, the tenant's configured fast-path
    threshold reaches the gateway (the artifact would override it if present)."""
    import cogniverse_agents.gateway_agent as gw
    from cogniverse_foundation.config.unified_config import RoutingConfigUnified

    d, _ = dispatcher
    monkeypatch.setattr(
        gw.GatewayAgent, "_load_artifact", lambda self: None, raising=False
    )
    d._config_manager.set_routing_config(
        RoutingConfigUnified(
            tenant_id="noartifact:noartifact", fast_path_confidence_threshold=0.65
        ),
        tenant_id="noartifact:noartifact",
    )

    agent = await d._get_or_build_gateway_agent("noartifact:noartifact")

    assert agent.deps.fast_path_confidence_threshold == 0.65


@pytest.mark.asyncio
async def test_same_tenant_reuses_the_cached_instance(dispatcher):
    d, _ = dispatcher

    first = await d._get_or_build_gateway_agent("acme:acme")
    second = await d._get_or_build_gateway_agent("acme:acme")

    assert first is second


@pytest.mark.asyncio
async def test_streaming_gateway_loads_the_tenant_artifact_and_telemetry(dispatcher):
    d, sentinel_tm = dispatcher
    d._registry = SimpleNamespace(
        get_agent=lambda name: SimpleNamespace(capabilities=["gateway"])
    )

    agent, typed_input = await d.create_streaming_agent(
        "gateway_agent", "find the clip", "globex:globex"
    )

    # Pre-fix the streaming path built a bare GatewayAgent and never set these.
    assert agent._artifact_tenant_id == "globex:globex"
    assert agent.telemetry_manager is sentinel_tm
    assert agent.deps.fast_path_confidence_threshold == 0.87
    assert typed_input.tenant_id == "globex:globex"


@pytest.mark.asyncio
async def test_streaming_and_dispatch_share_the_same_per_tenant_instance(dispatcher):
    d, _ = dispatcher
    d._registry = SimpleNamespace(
        get_agent=lambda name: SimpleNamespace(capabilities=["gateway"])
    )

    dispatched = await d._get_or_build_gateway_agent("acme:acme")
    streamed, _ = await d.create_streaming_agent("gateway_agent", "q", "acme:acme")

    assert dispatched is streamed


@pytest.mark.asyncio
async def test_cached_gateway_reloads_artifact_after_reload_interval(dispatcher):
    """A warm pod must pick up recalibrated thresholds without a restart.

    Once the reload interval has elapsed, a cache hit re-runs _load_artifact
    on the SAME instance, so values persisted by the optimization loop start
    serving; previously the artifact was read only on the cache-miss build
    and a warm pod kept the stale thresholds until restart."""
    d, _ = dispatcher
    d._gateway_artifact_ttl_s = 0.0

    first = await d._get_or_build_gateway_agent("acme:acme")
    assert first.deps.fast_path_confidence_threshold == 0.11

    _TENANT_THRESHOLD["acme:acme"] = 0.44
    try:
        second = await d._get_or_build_gateway_agent("acme:acme")
    finally:
        _TENANT_THRESHOLD["acme:acme"] = 0.11

    assert second is first
    assert second.deps.fast_path_confidence_threshold == 0.44


@pytest.mark.asyncio
async def test_cached_gateway_does_not_reload_inside_the_interval(dispatcher):
    """Within the reload interval a cache hit serves the loaded values with
    no artifact re-read — the refresh is bounded, not per-request."""
    d, _ = dispatcher

    first = await d._get_or_build_gateway_agent("acme:acme")
    assert first.deps.fast_path_confidence_threshold == 0.11

    _TENANT_THRESHOLD["acme:acme"] = 0.44
    try:
        second = await d._get_or_build_gateway_agent("acme:acme")
    finally:
        _TENANT_THRESHOLD["acme:acme"] = 0.11

    assert second is first
    assert second.deps.fast_path_confidence_threshold == 0.11


@pytest.mark.asyncio
async def test_concurrent_cold_dispatches_build_gateway_once(dispatcher):
    """Concurrent first-touches for a cold tenant must run ONE build, not N.

    Without an in-flight guard each concurrent dispatch runs a full gateway
    build (routing-config seed + artifact read) and discards all but one; the
    guard funnels them onto a single build and hands every caller that one
    instance.
    """
    import asyncio

    d, _ = dispatcher
    calls = {"n": 0}
    real_build = d._build_gateway_agent

    async def _counting_build(tenant_id):
        calls["n"] += 1
        await asyncio.sleep(0.05)  # widen the window so first-touches overlap
        return await real_build(tenant_id)

    d._build_gateway_agent = _counting_build

    results = await asyncio.gather(
        d._get_or_build_gateway_agent("acme:acme"),
        d._get_or_build_gateway_agent("acme:acme"),
        d._get_or_build_gateway_agent("acme:acme"),
    )

    assert calls["n"] == 1, "concurrent cold dispatches ran duplicate gateway builds"
    assert results[0] is results[1] is results[2]
    assert results[0]._artifact_tenant_id == "acme:acme"


@pytest.mark.asyncio
async def test_each_tenants_gateway_names_the_planner_the_registry_resolves_for_it(
    dispatcher,
):
    """The gateway the dispatcher builds labels a planned request with the
    tenant's planner: the one its routing configuration names, else the
    configured one; with none registered, the agent that searches the source."""
    from cogniverse_core.common.agent_models import AgentEndpoint
    from cogniverse_core.registries.agent_registry import (
        AgentRegistry,
        RegistrySnapshot,
        RegistryVersion,
        endpoint_data,
    )
    from cogniverse_foundation.config.unified_config import RoutingConfigUnified
    from tests.utils.shipped_agents import register_shipped_agents

    d, _ = dispatcher
    d._registry = register_shipped_agents(
        AgentRegistry(tenant_id="acme:acme", config_manager=d._config_manager)
    )
    outside = AgentEndpoint(
        name="notes_planner",
        url="http://plans.example:9000",
        capabilities=["search_planning"],
    )
    d._registry._apply(
        RegistrySnapshot(
            RegistryVersion("unit", 1),
            registered={"notes_planner": endpoint_data(outside)},
        )
    )
    d._config_manager.set_routing_config(
        RoutingConfigUnified(
            tenant_id="acme:acme",
            capability_agents={"search_planning": "notes_planner"},
        )
    )

    acme = await d._get_or_build_gateway_agent("acme:acme")
    globex = await d._get_or_build_gateway_agent("globex:globex")

    assert [await gateway._planned_by("document") for gateway in (acme, globex)] == [
        "notes_planner",
        "search_plan_agent",
    ]
    assert [await d._planner_name(t) for t in ("acme:acme", "globex:globex")] == [
        "notes_planner",
        "search_plan_agent",
    ]

    d._registry = register_shipped_agents(
        AgentRegistry(tenant_id="acme:acme", config_manager=d._config_manager),
        ["document_agent", "search_agent"],
    )

    assert [
        await gateway._planned_by(source)
        for gateway in (acme, globex)
        for source in ("document", "video")
    ] == ["document_agent", "search_agent"] * 2
    assert await d._planner_name("acme:acme") is None
