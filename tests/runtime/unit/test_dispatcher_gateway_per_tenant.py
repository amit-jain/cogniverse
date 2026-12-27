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


def _counted_builds(d) -> list[str]:
    """The tenants whose gateway ``d`` builds from here on, in build order."""
    built: list[str] = []
    real_build = d._build_gateway_agent

    async def build(tenant_id):
        built.append(tenant_id)
        return await real_build(tenant_id)

    d._build_gateway_agent = build
    return built


def _recorded_searches(d, sources: dict) -> list[list[str]]:
    """The tenant lists ``d`` is asked to prepare the searches of from here
    on; each tenant is answered with its ``sources``."""
    asked: list[list[str]] = []

    async def prepare_searches(tenant_ids):
        asked.append(list(tenant_ids))
        return {tenant_id: sources.get(tenant_id, []) for tenant_id in tenant_ids}

    d.prepare_searches = prepare_searches
    return asked


@pytest.mark.asyncio
async def test_a_prepared_gateway_is_the_one_the_tenants_requests_get(dispatcher):
    d, _ = dispatcher
    built = _counted_builds(d)

    prepared = await d.prepare_gateways(["acme:acme", "globex:globex"])
    held = [d._gateway_agents.get(t).agent for t in ("acme:acme", "globex:globex")]
    acme = await d._get_or_build_gateway_agent("acme:acme")
    globex = await d._get_or_build_gateway_agent("globex:globex")

    assert prepared == ["acme:acme", "globex:globex"]
    assert built == ["acme:acme", "globex:globex"]
    assert [id(agent) for agent in held] == [id(acme), id(globex)]
    assert (
        acme.deps.fast_path_confidence_threshold,
        globex.deps.fast_path_confidence_threshold,
    ) == (0.11, 0.87)


@pytest.mark.asyncio
async def test_requests_arriving_during_the_preparation_join_its_build(dispatcher):
    import asyncio

    d, _ = dispatcher
    built: list[str] = []
    real_build = d._build_gateway_agent
    building, release = asyncio.Event(), asyncio.Event()

    async def held_build(tenant_id):
        built.append(tenant_id)
        building.set()
        await release.wait()
        return await real_build(tenant_id)

    d._build_gateway_agent = held_build
    preparing = asyncio.create_task(d.prepare_gateways(["acme:acme"]))
    await building.wait()
    requests = [
        asyncio.create_task(d._get_or_build_gateway_agent("acme:acme"))
        for _ in range(8)
    ]
    await asyncio.sleep(0)
    assert [task.done() for task in [preparing, *requests]] == [False] * 9
    release.set()
    agents = await asyncio.gather(*requests)

    assert await preparing == ["acme:acme"]
    assert built == ["acme:acme"]
    assert {id(agent) for agent in agents} == {
        id(d._gateway_agents.get("acme:acme").agent)
    }


@pytest.mark.asyncio
async def test_a_gateway_that_cannot_be_prepared_is_left_to_its_first_request(
    dispatcher, caplog
):
    import logging

    d, _ = dispatcher
    built = _counted_builds(d)

    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.agent_dispatcher"):
        prepared = await d.prepare_gateways(
            ["acme:acme", "initech:initech", "globex:globex"]
        )
    with pytest.raises(KeyError) as refused:
        await d._get_or_build_gateway_agent("initech:initech")

    assert prepared == ["acme:acme", "globex:globex"]
    assert refused.value.args == ("initech:initech",)
    assert built == ["acme:acme", "initech:initech", "globex:globex", "initech:initech"]
    assert [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if "ateway of tenant" in record.getMessage()
    ] == [
        ("INFO", "Prepared the gateway of tenant acme:acme"),
        (
            "ERROR",
            "Gateway of tenant initech:initech was not prepared; its first "
            "request builds it",
        ),
        ("INFO", "Prepared the gateway of tenant globex:globex"),
    ]
    assert sorted(d._gateway_agents.keys()) == ["acme:acme", "globex:globex"]


@pytest.mark.asyncio
async def test_startup_prepares_the_listed_tenants_up_to_what_the_dispatcher_holds(
    dispatcher, caplog
):
    import logging
    import re

    from cogniverse_runtime.agent_dispatcher import GATEWAY_AGENT_CACHE_CAPACITY
    from cogniverse_runtime.main import prepare_tenants

    d, _ = dispatcher
    built = _counted_builds(d)
    searches = _recorded_searches(d, {"globex:globex": ["video", "wiki"]})

    async def listed():
        return ["globex:globex", "acme:acme", "initech:initech"]

    assert GATEWAY_AGENT_CACHE_CAPACITY == 64
    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.main"):
        await prepare_tenants(d, listed, limit=2)

    assert built == ["globex:globex", "acme:acme"]
    assert searches == [["globex:globex", "acme:acme"]]
    assert [
        re.sub(r"in [0-9.]+ ms", "in N ms", record.getMessage())
        for record in caplog.records
        if record.name == "cogniverse_runtime.main"
    ] == [
        "Prepared the gateways of 2 of 3 tenants in N ms",
        "Prepared 2 searches of 2 tenants in N ms",
    ]


@pytest.mark.asyncio
async def test_a_tenant_listing_that_fails_prepares_nothing_and_says_so(
    dispatcher, caplog
):
    import logging

    from cogniverse_runtime.main import prepare_tenants

    d, _ = dispatcher
    built = _counted_builds(d)
    searches = _recorded_searches(d, {})

    async def unavailable():
        raise ConnectionError("tenant registry down")

    with caplog.at_level(logging.INFO, logger="cogniverse_runtime.main"):
        await prepare_tenants(d, unavailable)
    assert searches == []
    acme = await d._get_or_build_gateway_agent("acme:acme")

    assert [
        (record.levelname, record.getMessage(), str(record.exc_info[1]))
        for record in caplog.records
        if record.name == "cogniverse_runtime.main"
    ] == [
        (
            "ERROR",
            "Tenants could not be listed; each tenant's first request builds "
            "its gateway and its search",
            "tenant registry down",
        )
    ]
    assert built == ["acme:acme"]
    assert acme.deps.fast_path_confidence_threshold == 0.11


def _counted_loads(monkeypatch, gate=None) -> list[str]:
    """The tenants whose artifact is read from here on; each read waits for
    ``gate`` when one is given."""
    import cogniverse_agents.gateway_agent as gw

    loads: list[str] = []
    load = gw.GatewayAgent._load_artifact

    def counted(self):
        loads.append(self._artifact_tenant_id)
        if gate is not None:
            assert gate.wait(timeout=20)
        load(self)

    monkeypatch.setattr(gw.GatewayAgent, "_load_artifact", counted)
    return loads


def _aged(d, tenant_id: str, seconds_before_the_interval_ends: float):
    import time

    entry = d._gateway_agents.get(tenant_id)
    entry.loaded_at = time.monotonic() - (
        d._gateway_artifact_ttl_s - seconds_before_the_interval_ends
    )
    return entry


@pytest.mark.asyncio
async def test_a_held_gateway_is_reread_before_its_interval_ends(
    dispatcher, monkeypatch
):
    import time

    from cogniverse_runtime.agent_dispatcher import (
        GATEWAY_REFRESH_INTERVAL_S,
        GATEWAY_REFRESH_LEAD_S,
        RELOAD_RETRY_COOLDOWN_S,
    )

    assert (GATEWAY_REFRESH_INTERVAL_S, GATEWAY_REFRESH_LEAD_S) == (10.0, 20.0)
    assert GATEWAY_REFRESH_INTERVAL_S == RELOAD_RETRY_COOLDOWN_S
    d, _ = dispatcher
    d._gateway_artifact_ttl_s = 300.0
    acme = await d._get_or_build_gateway_agent("acme:acme")
    await d._get_or_build_gateway_agent("globex:globex")
    loads = _counted_loads(monkeypatch)
    due = _aged(d, "acme:acme", GATEWAY_REFRESH_LEAD_S - 1.0)
    not_due = _aged(d, "globex:globex", GATEWAY_REFRESH_LEAD_S + 5.0)
    stamped = not_due.loaded_at

    monkeypatch.setitem(_TENANT_THRESHOLD, "acme:acme", 0.44)
    reread = await d.refresh_due_gateways()
    served = await d._get_or_build_gateway_agent("acme:acme")

    assert reread == ["acme:acme"]
    assert loads == ["acme:acme"]
    assert served is acme
    assert served.deps.fast_path_confidence_threshold == 0.44
    assert 0.0 <= time.monotonic() - due.loaded_at < 5.0
    assert not_due.loaded_at == stamped


@pytest.mark.asyncio
async def test_requests_during_a_background_reread_are_served_what_is_held(
    dispatcher, monkeypatch
):
    import asyncio
    import threading

    from cogniverse_runtime.agent_dispatcher import GATEWAY_REFRESH_LEAD_S

    d, _ = dispatcher
    d._gateway_artifact_ttl_s = 300.0
    acme = await d._get_or_build_gateway_agent("acme:acme")
    gate = threading.Event()
    loads = _counted_loads(monkeypatch, gate)
    _aged(d, "acme:acme", GATEWAY_REFRESH_LEAD_S - 1.0)
    monkeypatch.setitem(_TENANT_THRESHOLD, "acme:acme", 0.44)

    rereading = asyncio.create_task(d.refresh_due_gateways())
    while loads != ["acme:acme"]:
        await asyncio.sleep(0.005)
    during = await asyncio.wait_for(
        asyncio.gather(*(d._get_or_build_gateway_agent("acme:acme") for _ in range(8))),
        timeout=5,
    )
    held = [agent.deps.fast_path_confidence_threshold for agent in during]
    also = await d.refresh_due_gateways()
    gate.set()

    assert await rereading == ["acme:acme"]
    assert {id(agent) for agent in during} == {id(acme)}
    assert held == [0.11] * 8
    assert also == []
    assert loads == ["acme:acme"]
    assert acme.deps.fast_path_confidence_threshold == 0.44


@pytest.mark.asyncio
async def test_a_background_reread_that_fails_keeps_what_is_held_and_is_due_again(
    dispatcher, monkeypatch
):
    import time

    import cogniverse_agents.gateway_agent as gw
    from cogniverse_runtime.agent_dispatcher import (
        GATEWAY_REFRESH_LEAD_S,
        RELOAD_RETRY_COOLDOWN_S,
    )

    d, _ = dispatcher
    d._gateway_artifact_ttl_s = 300.0
    acme = await d._get_or_build_gateway_agent("acme:acme")
    entry = _aged(d, "acme:acme", GATEWAY_REFRESH_LEAD_S - 1.0)
    attempts: list[str] = []

    def down(self):
        attempts.append(self._artifact_tenant_id)
        raise ConnectionError("artifact store down")

    monkeypatch.setattr(gw.GatewayAgent, "_load_artifact", down)

    first = await d.refresh_due_gateways()
    age = time.monotonic() - entry.loaded_at
    served = await d._get_or_build_gateway_agent("acme:acme")
    second = await d.refresh_due_gateways()

    assert (first, second) == (["acme:acme"], ["acme:acme"])
    assert attempts == ["acme:acme", "acme:acme"]
    assert (
        300.0 - RELOAD_RETRY_COOLDOWN_S <= age < 300.0 - RELOAD_RETRY_COOLDOWN_S + 5.0
    )
    assert served is acme
    assert served.deps.fast_path_confidence_threshold == 0.11


@pytest.mark.asyncio
async def test_held_gateways_are_checked_until_the_task_is_cancelled(
    dispatcher, monkeypatch
):
    import asyncio

    from cogniverse_runtime.agent_dispatcher import GATEWAY_REFRESH_LEAD_S

    d, _ = dispatcher
    assert await d.refresh_due_gateways() == []
    d._gateway_artifact_ttl_s = 300.0
    acme = await d._get_or_build_gateway_agent("acme:acme")
    loads = _counted_loads(monkeypatch)
    _aged(d, "acme:acme", GATEWAY_REFRESH_LEAD_S - 1.0)
    monkeypatch.setitem(_TENANT_THRESHOLD, "acme:acme", 0.44)

    keeping = asyncio.create_task(d.keep_gateways_fresh(interval_s=0.01))
    while acme.deps.fast_path_confidence_threshold != 0.44:
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)
    keeping.cancel()
    ended = await asyncio.gather(keeping, return_exceptions=True)

    assert [type(result) for result in ended] == [asyncio.CancelledError]
    assert loads == ["acme:acme"]
