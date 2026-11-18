"""The dispatcher binds each tenant's gateway to the index router through the
tenant's servable indexes and its calibrated router adapter.

Real Vespa holds the tenants' config, their deployed-schema rows and the
adapter registry; the router and GLiNER services answer from recordings
through the production clients over HTTP.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

import pytest

from cogniverse_agents.adapter_loader import ActiveAdapterResolver, AdapterLookupError
from cogniverse_agents.gateway_agent import GatewayInput
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    ROUTER_QUERY_PREFIX,
)
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.memory_store import (
    register_deployed_schema,
    unregister_deployed_schema,
)
from tests.utils.recorded_endpoints import (
    GLICLASS_MODEL,
    recorded_gliclass_router,
    recorded_gliner_client,
)

pytestmark = pytest.mark.integration

_SHIPPED = json.loads(
    (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
)
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _SHIPPED["backend"]["profiles"].values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}
THRESHOLDS = {
    "bind": 0.9,
    "top2_floor": 0.3,
    "holdout": 40,
    "bound": 30,
    "bound_right": 29,
    "top2": 6,
    "top2_right": 6,
}
VIDEO_PROBS = {"video": 0.95, "document": 0.05}
_REGISTERED: list[tuple[str, str]] = []


@pytest.fixture(scope="module")
def services():
    answers = {f"{ROUTER_QUERY_PREFIX}man lifting": VIDEO_PROBS}
    with (
        recorded_gliclass_router(answers) as (router, sent),
        recorded_gliner_client([], model_name="urchade/gliner_large-v2.1") as gliner,
    ):
        yield {"router_url": router._url, "gliner_url": gliner._url, "sent": sent}


@pytest.fixture(scope="module")
def config_manager(shared_vespa, services):
    config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost", backend_port=shared_vespa["http_port"]
        )
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=shared_vespa["http_port"],
            inference_service_urls={
                **_SERVICE_URLS,
                "gliclass": services["router_url"],
                "gliner": services["gliner_url"],
            },
        )
    )
    yield config_manager
    while _REGISTERED:
        unregister_deployed_schema(config_manager, *_REGISTERED.pop())


@pytest.fixture(scope="module")
def registry(shared_vespa):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    return AdapterRegistry(
        store=VespaAdapterStore(
            backend_url="http://localhost", backend_port=shared_vespa["http_port"]
        )
    )


def _tenant(config_manager, *, document: bool, router: bool = True) -> str:
    """A tenant with the built-in video schema deployed and, when asked, a
    stored and deployed document profile; its routing config names the
    router model when ``router``."""
    tenant_id = f"router_{uuid.uuid4().hex[:8]}"
    register_deployed_schema(
        config_manager, tenant_id, "video_colpali_smol500_mv_frame"
    )
    _REGISTERED.append((tenant_id, "video_colpali_smol500_mv_frame"))
    if document:
        data = _SHIPPED["backend"]["profiles"]["document_text_semantic"]
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict("document_text_semantic", data),
            tenant_id=tenant_id,
        )
        register_deployed_schema(config_manager, tenant_id, data["schema_name"])
        _REGISTERED.append((tenant_id, data["schema_name"]))
    config_manager.set_routing_config(
        RoutingConfigUnified(
            tenant_id=tenant_id, router_model=GLICLASS_MODEL if router else None
        ),
        tenant_id=tenant_id,
    )
    return tenant_id


def _adapter(registry, tenant_id: str, *, calibrated: bool = True) -> str:
    adapter_id = registry.register_adapter(
        tenant_id=tenant_id,
        name="gateway_router",
        version=uuid.uuid4().hex[:6],
        base_model=GLICLASS_MODEL,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=f"/adapters/{tenant_id}",
        agent_type="gateway_router",
        adapter_uri=f"s3://router-adapters/{tenant_id}/{uuid.uuid4().hex[:6]}",
        metrics={"router_thresholds": THRESHOLDS} if calibrated else {},
    )
    registry.activate_adapter(adapter_id)
    return adapter_id


def _dispatcher(config_manager, tenant_id: str, registry) -> AgentDispatcher:
    dispatcher = AgentDispatcher(
        agent_registry=AgentRegistry(
            tenant_id=tenant_id, config_manager=config_manager
        ),
        config_manager=config_manager,
        schema_loader=None,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: registry, ttl_s=0.0
    )
    return dispatcher


def _binding(agent) -> tuple:
    router = agent._router
    if router is None:
        return None
    return (list(router.labels), router.adapter, router.bind, router.top2_floor)


async def test_the_gateway_routes_with_the_tenants_indexes_and_calibrated_adapter(
    config_manager, registry, services
):
    tenant_id = _tenant(config_manager, document=True)
    adapter_id = _adapter(registry, tenant_id)
    adapter = registry.get_adapter(adapter_id)
    dispatcher = _dispatcher(config_manager, tenant_id, registry)
    services["sent"].clear()

    agent = await dispatcher._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(query="man lifting", tenant_id=tenant_id)
    )

    assert _binding(agent) == (
        ["video", "document"],
        (adapter_id, adapter.adapter_uri),
        0.9,
        0.3,
    )
    assert services["sent"] == [
        {
            "queries": [f"{ROUTER_QUERY_PREFIX}man lifting"],
            "instruction": ROUTER_INSTRUCTION,
            "labels": {
                "video": ROUTER_CRITERIA["video"],
                "document": ROUTER_CRITERIA["document"],
            },
            "adapter": {"id": adapter_id, "uri": adapter.adapter_uri},
            "model": GLICLASS_MODEL,
        }
    ]
    assert (out.router_decision, out.modality, out.routed_to) == (
        "bound",
        "video",
        "search_agent",
    )


async def test_a_tenant_without_its_own_adapter_routes_with_the_shared_one(
    config_manager, registry
):
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_router")
    shared_id = _adapter(registry, SYSTEM_TENANT_ID)
    try:
        tenant_id = _tenant(config_manager, document=True)
        agent = await _dispatcher(
            config_manager, tenant_id, registry
        )._get_or_build_gateway_agent(tenant_id)
        shared = registry.get_adapter(shared_id)
    finally:
        registry.delete_adapter(shared_id)
        if previous is not None:
            registry.activate_adapter(previous.adapter_id)

    assert _binding(agent) == (
        ["video", "document"],
        (shared_id, shared.adapter_uri),
        0.9,
        0.3,
    )


@pytest.mark.parametrize(
    "router, calibrated",
    [(True, False), (False, True)],
    ids=["uncalibrated-adapter", "no-router-model"],
)
async def test_without_a_router_model_or_calibration_gliner_decides(
    config_manager, registry, router, calibrated
):
    tenant_id = _tenant(config_manager, document=True, router=router)
    _adapter(registry, tenant_id, calibrated=calibrated)

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(query="man lifting", tenant_id=tenant_id)
    )

    assert (_binding(agent), out.router_decision) == (None, None)


async def test_a_single_index_tenant_routes_there_without_an_adapter(
    config_manager, registry
):
    tenant_id = _tenant(config_manager, document=False)

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(query="a yellow t", tenant_id=tenant_id)
    )

    assert _binding(agent) == (["video"], None, None, None)
    assert (out.router_decision, out.modality, out.routed_to) == (
        "single_index",
        "video",
        "search_agent",
    )


async def test_an_unreadable_adapter_registry_fails_the_build_by_name(
    config_manager,
):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    tenant_id = _tenant(config_manager, document=True)
    dead = AdapterRegistry(
        store=VespaAdapterStore(backend_url="http://127.0.0.1", backend_port=29071)
    )

    with pytest.raises(AdapterLookupError) as caught:
        await _dispatcher(config_manager, tenant_id, dead)._get_or_build_gateway_agent(
            tenant_id
        )

    assert str(caught.value).startswith(
        f"adapter registry lookup failed for tenant {tenant_id!r}, "
        "agent type 'gateway_router': "
    )


async def test_a_reload_routes_with_a_newly_activated_adapter(config_manager, registry):
    tenant_id = _tenant(config_manager, document=True)
    first = _adapter(registry, tenant_id)
    dispatcher = _dispatcher(config_manager, tenant_id, registry)
    agent = await dispatcher._get_or_build_gateway_agent(tenant_id)
    second = _adapter(registry, tenant_id)
    dispatcher._gateway_agents.get(tenant_id).loaded_at = time.monotonic() - 10**6

    reloaded = await dispatcher._get_or_build_gateway_agent(tenant_id)

    assert reloaded is agent
    assert (first != second, agent._router.adapter[0]) == (True, second)


async def test_concurrent_tenants_share_one_router_client(config_manager, registry):
    tenants = [_tenant(config_manager, document=True) for _ in range(4)]
    for tenant_id in tenants:
        _adapter(registry, tenant_id)
    dispatcher = _dispatcher(config_manager, tenants[0], registry)

    agents = await asyncio.gather(
        *(dispatcher._get_or_build_gateway_agent(t) for t in tenants * 2)
    )

    assert len(dispatcher._router_clients) == 1
    (client,) = dispatcher._router_clients.values()
    assert [agent._router.client is client for agent in agents] == [True] * 8
    assert [agent._artifact_tenant_id for agent in agents] == tenants * 2
