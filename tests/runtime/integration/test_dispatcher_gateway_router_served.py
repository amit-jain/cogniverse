"""Two tenants' gateways route through the served GLiClass router at the same
time, each with its own adapter.

Real Vespa holds the tenants' config, their deployed-schema rows and the
adapter registry; the cluster's gliclass and GLiNER services answer; the
routing spans land in a real Phoenix. Both adapters carry the recorded
reference adapter's weights, uploaded under two prefixes of the cluster's
MinIO, so every answer is the recorded one and the adapter id on each span is
what tells the tenants' requests apart.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cogniverse_agents.adapter_loader import ActiveAdapterResolver
from cogniverse_agents.gateway_agent import (
    GatewayAgent,
    GatewayDeps,
    GatewayInput,
    RouterBinding,
)
from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_QUERY_PREFIX,
)
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.telemetry.span_contract import read_span_io
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.cli.integration.test_gliclass_image_serving import (
    ADAPTER_DIR,
    POD_ADAPTER_DIR,
    POD_SELECTOR,
    REFERENCE,
    TOLERANCE,
    UPLOAD,
    _kubectl,
)
from tests.utils.memory_store import (
    register_deployed_schema,
    unregister_deployed_schema,
)
from tests.utils.shipped_agents import (
    SHIPPED_ROUTE_AGENTS,
    register_shipped_agents,
    shipped_planner_agent,
    shipped_route_agent,
)

pytestmark = [pytest.mark.integration, pytest.mark.local_only]

_SHIPPED = json.loads(
    (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
)
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _SHIPPED["backend"]["profiles"].values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}
VIDEO_SCHEMA = "video_embeddinggemma2_sv_chunk_30s"
# One profile per remaining router index, so each tenant serves all four.
PROFILES = ("image_embeddinggemma2_sv", "audio_clap_semantic", "document_text_semantic")
QUERIES = [text.removeprefix(ROUTER_QUERY_PREFIX) for text in REFERENCE["texts"]]
THRESHOLDS = {
    "bind": 0.9,
    "top2_floor": 0.3,
    "holdout": 40,
    "bound": 30,
    "bound_right": 29,
    "top2": 6,
    "top2_right": 6,
}
_REGISTERED: list[tuple[str, str]] = []
ASKS_FOR_A_REPORT = [
    "Find videos about machine learning and write a detailed report",
    "write a detailed report about videos on machine learning",
    "create a detailed report on renewable energy",
]
ASKS_FOR_A_SUMMARY = [
    "summarize the research papers",
    "give me a summary of the videos about cooking",
    "what are the key points of the winter safety note",
]
# Requests the gateway served that ask for neither.
ASKS_FOR_NEITHER = [
    "why can't we say where the discus clip was filmed",
    "what game is being played at night and what colour is the ball",
    "evaluate how the two onboarding guides differ",
    "download an adapter from object storage and check its files before loading",
    "reranker score ensemble",
]


@pytest.fixture(scope="module")
def telemetry(phoenix_container):
    import cogniverse_foundation.telemetry.manager as manager_module
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    manager = TelemetryManager(
        TelemetryConfig(
            otlp_endpoint=phoenix_container["grpc_endpoint"],
            provider_config={
                "http_endpoint": phoenix_container["http_endpoint"],
                "grpc_endpoint": phoenix_container["grpc_endpoint"],
            },
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    manager_module._telemetry_manager = manager
    yield manager
    manager.shutdown()
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


@pytest.fixture(scope="module")
def config_manager(shared_vespa, remote_inference):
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
                "gliclass": remote_inference.resolve("gliclass").base_url,
                "gliner": remote_inference.resolve("gliner").base_url,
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


@pytest.fixture(scope="module")
def adapter_uris(remote_inference):
    """The reference adapter under two prefixes of the cluster's MinIO."""
    remote_inference.resolve("gliclass")
    pods = json.loads(_kubectl("get", "pods", "-l", POD_SELECTOR, "-o", "json"))
    (pod,) = [
        p["metadata"]["name"]
        for p in pods["items"]
        if p["status"].get("phase") == "Running"
    ]
    _kubectl("exec", pod, "--", "mkdir", "-p", POD_ADAPTER_DIR)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        _kubectl("cp", str(ADAPTER_DIR / name), f"{pod}:{POD_ADAPTER_DIR}/{name}")
    prefixes = [f"test-adapters/{uuid.uuid4().hex}" for _ in range(2)]
    for prefix in prefixes:
        args = ("router-adapters", prefix, POD_ADAPTER_DIR, "put")
        _kubectl("exec", pod, "--", "python", "-c", UPLOAD, *args)
    yield [f"s3://router-adapters/{prefix}" for prefix in prefixes]
    for prefix in prefixes:
        args = ("router-adapters", prefix, POD_ADAPTER_DIR, "delete")
        _kubectl("exec", pod, "--", "python", "-c", UPLOAD, *args)
    _kubectl("exec", pod, "--", "rm", "-rf", POD_ADAPTER_DIR)


def _tenant(config_manager) -> str:
    """A tenant serving all four router indexes, routing with the router, in
    the canonical form the request boundary hands the gateway."""
    tenant_id = canonical_tenant_id(f"router_{uuid.uuid4().hex[:8]}")
    register_deployed_schema(config_manager, tenant_id, VIDEO_SCHEMA)
    _REGISTERED.append((tenant_id, VIDEO_SCHEMA))
    for name in PROFILES:
        data = _SHIPPED["backend"]["profiles"][name]
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(name, data), tenant_id=tenant_id
        )
        register_deployed_schema(config_manager, tenant_id, data["schema_name"])
        _REGISTERED.append((tenant_id, data["schema_name"]))
    config_manager.set_routing_config(
        RoutingConfigUnified(tenant_id=tenant_id, router_enabled=True),
        tenant_id=tenant_id,
    )
    return tenant_id


def _adapter(registry, tenant_id: str, uri: str) -> str:
    adapter_id = registry.register_adapter(
        tenant_id=tenant_id,
        name="gateway_router",
        version=uuid.uuid4().hex[:6],
        base_model=REFERENCE["model"],
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=f"/adapters/{tenant_id}",
        agent_type="gateway_router",
        adapter_uri=uri,
        metrics={"router_thresholds": THRESHOLDS},
    )
    registry.activate_adapter(adapter_id)
    return adapter_id


async def _routing_spans(
    telemetry, tenant_id: str, count: int = len(QUERIES)
) -> dict[str, dict]:
    """Per query, the output of the tenant's ``count`` ``cogniverse.routing``
    spans."""
    provider = telemetry.get_provider(tenant_id=tenant_id)
    project = telemetry.config.get_project_name(tenant_id)
    deadline = time.monotonic() + 60
    while True:
        end = datetime.now(timezone.utc)
        spans = await provider.traces.get_all_spans(
            project=project,
            start_time=end - timedelta(hours=1),
            end_time=end,
            filters={"name": "cogniverse.routing"},
        )
        if len(spans) == count or time.monotonic() > deadline:
            break
        await asyncio.sleep(2)
    outputs = {}
    for _, row in spans.iterrows():
        io = read_span_io(row)
        outputs[io["input"]] = io["output"]
    return outputs


async def test_concurrent_tenants_route_each_with_its_own_served_adapter(
    config_manager, registry, telemetry, adapter_uris
):
    tenants = [_tenant(config_manager) for _ in adapter_uris]
    adapter_ids = {
        tenant: _adapter(registry, tenant, uri)
        for tenant, uri in zip(tenants, adapter_uris)
    }
    dispatcher = AgentDispatcher(
        agent_registry=register_shipped_agents(
            AgentRegistry(tenant_id=tenants[0], config_manager=config_manager),
            SHIPPED_ROUTE_AGENTS,
        ),
        config_manager=config_manager,
        schema_loader=None,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: registry, ttl_s=0.0
    )
    agents = {
        tenant: await dispatcher._get_or_build_gateway_agent(tenant)
        for tenant in tenants
    }
    plan = [(tenant, query) for query in QUERIES for tenant in tenants]
    barrier = asyncio.Barrier(len(plan))

    async def route(tenant, query):
        await barrier.wait()
        return await agents[tenant]._process_impl(
            GatewayInput(query=query, tenant_id=tenant)
        )

    outputs = await asyncio.gather(*(route(t, q) for t, q in plan))
    telemetry.force_flush(timeout_millis=10000)

    for (tenant, query), out in zip(plan, outputs):
        reference = REFERENCE["adapter"][QUERIES.index(query)]
        assert list(out.router_probabilities) == list(reference), (tenant, query)
        worst = max(abs(out.router_probabilities[k] - v) for k, v in reference.items())
        assert worst <= TOLERANCE, (tenant, query, worst)
    for tenant in tenants:
        spans = await _routing_spans(telemetry, tenant)
        assert {query: spans[query]["router_adapter_id"] for query in spans} == {
            query: adapter_ids[tenant] for query in QUERIES
        }, tenant


async def test_the_served_base_model_decides_the_form_of_each_reply(
    remote_inference, telemetry
):
    """The gateway asks the cluster's router and GLiNER; each decision's span
    is read back from Phoenix."""
    tenant = canonical_tenant_id(f"form_{uuid.uuid4().hex[:8]}")
    agent = GatewayAgent(
        deps=GatewayDeps(
            gliner_inference_url=remote_inference.resolve("gliner").base_url
        )
    )
    agent.set_routes(shipped_route_agent, shipped_planner_agent)
    agent.set_telemetry_manager(telemetry)
    agent.set_router(
        RouterBinding(
            RemoteGliclassClient(
                remote_inference.resolve("gliclass").base_url, REFERENCE["model"]
            ),
            dict(ROUTER_CRITERIA),
            None,
            None,
            None,
            None,
            None,
        )
    )
    queries = ASKS_FOR_A_REPORT + ASKS_FOR_A_SUMMARY + ASKS_FOR_NEITHER

    outs = [
        await agent._process_impl(GatewayInput(query=query, tenant_id=tenant))
        for query in queries
    ]
    telemetry.force_flush(timeout_millis=10000)

    assert [(out.form_decision, out.generation_type) for out in outs] == (
        [("report", "detailed_report")] * 3
        + [("summary", "summary")] * 3
        + [("neither", "raw_results")] * 5
    )
    spans = await _routing_spans(telemetry, tenant, len(queries))
    assert {
        query: (
            span["form_decision"],
            span["generation_type"],
            span["form_report_probability"],
            span["form_summary_probability"],
        )
        for query, span in spans.items()
    } == {
        out.query: (
            out.form_decision,
            out.generation_type,
            out.form_report_probability,
            out.form_summary_probability,
        )
        for out in outs
    }
