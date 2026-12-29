"""The dispatcher binds each tenant's gateway to its sources and, when the
router is on, to the router with the tenant's calibrated router adapter.

Real Vespa holds the tenants' config, their deployed-schema rows and the
adapter registry; the router and GLiNER services answer from recordings
through the production clients over HTTP.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path

import pytest

from cogniverse_agents.adapter_loader import ActiveAdapterResolver, AdapterLookupError
from cogniverse_agents.gateway_agent import GatewayInput, RouterBinding
from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_core.common.router_vocabulary import (
    FORM_CRITERIA,
    FORM_INSTRUCTION,
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    ROUTER_QUERY_PREFIX,
    STEP_AGENT_INSTRUCTION,
    STEP_AGENT_NONE,
    STEP_AGENT_NONE_CRITERION,
    STEPS_CRITERIA,
    STEPS_INSTRUCTION,
    WANTS_CRITERIA,
    WANTS_INSTRUCTION,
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
    InMemoryConfigStore,
    register_deployed_schema,
    unregister_deployed_schema,
)
from tests.utils.recorded_endpoints import (
    GLICLASS_MODEL,
    recorded_gliclass_router,
    recorded_gliner_client,
)
from tests.utils.shipped_agents import register_shipped_agents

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
# The shipped profile each source is served from in these tenants.
PROFILE_OF_SOURCE = {
    "document": "document_text_semantic",
    "code": "code_lateon_mv",
    "wiki": "wiki_semantic",
}
CODE_QUERY = "where is the search rewrite time budget defined"
WIKI_QUERY = "which snow video did we choose for the safety reel"
ANSWERS = {
    f"{ROUTER_QUERY_PREFIX}man lifting": {"video": 0.95, "document": 0.05},
    f"{ROUTER_QUERY_PREFIX}{CODE_QUERY}": {
        "video": 0.01,
        "document": 0.02,
        "code": 0.96,
        "wiki": 0.01,
    },
    f"{ROUTER_QUERY_PREFIX}{WIKI_QUERY}": {
        "video": 0.03,
        "document": 0.01,
        "code": 0.01,
        "wiki": 0.95,
    },
}
_REGISTERED: list[tuple[str, str]] = []


def _shipped_step_agents() -> dict:
    """The agents a tenant on the shipped configuration may have take a step,
    as its dispatcher derives them."""
    store = InMemoryConfigStore()
    store.initialize()
    manager = ConfigManager(store=store)
    return AgentDispatcher(
        agent_registry=register_shipped_agents(
            AgentRegistry(tenant_id="shipped:steps", config_manager=manager)
        ),
        config_manager=manager,
        schema_loader=None,
    )._plan_step_agents("shipped:steps")


SHIPPED_STEP_AGENTS = _shipped_step_agents()
STEP_LABELS = {**SHIPPED_STEP_AGENTS, STEP_AGENT_NONE: STEP_AGENT_NONE_CRITERION}
NO_STEP_AGENT = {**dict.fromkeys(STEP_LABELS, 0.0), STEP_AGENT_NONE: 1.0}
ANSWERS.update(
    dict.fromkeys(
        (
            "man lifting",
            CODE_QUERY,
            WIKI_QUERY,
            "what memory limit does the router sidecar get",
            "the wiki page about the reel",
            "a yellow t",
        ),
        NO_STEP_AGENT,
    )
)
ANSWERS[f"{ROUTER_QUERY_PREFIX}man lifting"].update(NO_STEP_AGENT)


@pytest.fixture(scope="module")
def services():
    """The recorded router and GLiNER services; a test that puts a callable in
    ``hooks`` has it called with the service's name as each request arrives."""
    hooks: list = []
    with (
        recorded_gliclass_router(
            ANSWERS, on_request=lambda: [hook("router") for hook in hooks]
        ) as (router, sent),
        recorded_gliner_client(
            [],
            model_name="urchade/gliner_large-v2.1",
            on_request=lambda: [hook("gliner") for hook in hooks],
        ) as gliner,
    ):
        yield {
            "router_url": router._url,
            "gliner_url": gliner._url,
            "sent": sent,
            "hooks": hooks,
        }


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


def _tenant(
    config_manager,
    sources: tuple[str, ...] = ("video", "document"),
    *,
    router: bool | None = None,
) -> str:
    """A tenant serving ``sources``: the built-in video schema deployed for
    video, the shipped profile stored and its schema deployed for any other.
    ``router`` stores a routing config switching the router on or off; None
    stores none, so the defaults apply."""
    tenant_id = f"router_{uuid.uuid4().hex[:8]}"
    for source in sources:
        if source == "video":
            schema = "video_embeddinggemma2_sv_chunk_30s"
        else:
            name = PROFILE_OF_SOURCE[source]
            data = _SHIPPED["backend"]["profiles"][name]
            config_manager.add_backend_profile(
                BackendProfileConfig.from_dict(name, data), tenant_id=tenant_id
            )
            schema = data["schema_name"]
        register_deployed_schema(config_manager, tenant_id, schema)
        _REGISTERED.append((tenant_id, schema))
    if router is not None:
        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=tenant_id, router_enabled=router),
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
        agent_registry=register_shipped_agents(
            AgentRegistry(tenant_id=tenant_id, config_manager=config_manager)
        ),
        config_manager=config_manager,
        schema_loader=None,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: registry, ttl_s=0.0
    )
    return dispatcher


def _question_adapter(registry, question: str, metrics: dict | None = None) -> str:
    """An active ``__system__`` adapter for the ``steps``, ``wants`` or
    ``step_agent`` question."""
    adapter_id = registry.register_adapter(
        tenant_id=SYSTEM_TENANT_ID,
        name=f"gateway_{question}",
        version=uuid.uuid4().hex[:6],
        base_model=GLICLASS_MODEL,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=f"/adapters/{question}",
        agent_type=f"gateway_{question}",
        adapter_uri=f"s3://router-adapters/{question}/{uuid.uuid4().hex[:6]}",
        metrics=metrics or {},
    )
    registry.activate_adapter(adapter_id)
    return adapter_id


def _binding(agent) -> tuple:
    """``(sources, router on, source adapter, bind, top2_floor, steps
    adapter, wants adapter)`` the gateway holds."""
    router = agent._router
    if router is None:
        return None
    return (
        list(router.labels),
        router.client is not None,
        router.adapter,
        router.bind,
        router.top2_floor,
        router.steps_adapter,
        router.wants_adapter,
    )


def _named(adapter) -> dict | None:
    return {"id": adapter[0], "uri": adapter[1]} if adapter else None


def _steps_question(adapter=None) -> dict:
    return {
        "instruction": STEPS_INSTRUCTION,
        "labels": dict(STEPS_CRITERIA),
        "adapter": _named(adapter),
    }


def _wants_question(adapter=None) -> dict:
    return {
        "instruction": WANTS_INSTRUCTION,
        "labels": dict(WANTS_CRITERIA),
        "adapter": _named(adapter),
    }


def _form_question() -> dict:
    return {
        "instruction": FORM_INSTRUCTION,
        "labels": dict(FORM_CRITERIA),
        "adapter": None,
    }


def _source_question(sources, adapter) -> dict:
    return {
        "instruction": ROUTER_INSTRUCTION,
        "labels": {source: ROUTER_CRITERIA[source] for source in sources},
        "adapter": _named(adapter),
    }


def _request(query: str, *questions: dict) -> dict:
    """The one request the gateway sends the router for ``query``: the given
    questions, then which agent takes a step, asked about the query as typed."""
    return {
        "queries": [f"{ROUTER_QUERY_PREFIX}{query}"],
        "questions": [
            *questions,
            {
                "instruction": STEP_AGENT_INSTRUCTION,
                "labels": STEP_LABELS,
                "adapter": None,
                "queries": [query],
            },
        ],
        "model": GLICLASS_MODEL,
    }


def _routed(out) -> tuple:
    return (out.router_decision, out.modality, out.complexity, out.routed_to)


async def test_the_gateway_routes_with_the_tenants_sources_and_calibrated_adapter(
    config_manager, registry, services
):
    tenant_id = _tenant(config_manager, router=True)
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
        True,
        (adapter_id, adapter.adapter_uri),
        0.9,
        0.3,
        None,
        None,
    )
    assert services["sent"] == [
        _request(
            "man lifting",
            _source_question(("video", "document"), (adapter_id, adapter.adapter_uri)),
            _steps_question(),
            _wants_question(),
            _form_question(),
        )
    ]
    assert _routed(out) == ("bound", "video", "simple", "search_agent")
    assert (out.steps_decision, out.steps_several_probability) == ("one", 0.0)


async def test_entity_detection_and_the_router_question_are_asked_at_once(
    config_manager, registry, services
):
    """Each service holds its request until the other's has arrived too: a
    gateway asking one after the other leaves the first waiting out the
    barrier, which breaks it."""
    tenant_id = _tenant(config_manager, router=True)
    _adapter(registry, tenant_id)
    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    barrier = threading.Barrier(2, timeout=5.0)
    arrived: list[str] = []

    def meet(service: str) -> None:
        arrived.append(service)
        barrier.wait()

    services["hooks"].append(meet)
    try:
        out = await agent._process_impl(
            GatewayInput(query="man lifting", tenant_id=tenant_id)
        )
    finally:
        services["hooks"].clear()

    assert (sorted(arrived), barrier.broken) == (["gliner", "router"], False)
    assert _routed(out) == ("bound", "video", "simple", "search_agent")


async def test_the_router_is_on_for_a_tenant_with_no_routing_config(
    config_manager, registry, services
):
    tenant_id = _tenant(config_manager)
    adapter_id = _adapter(registry, tenant_id)
    services["sent"].clear()

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(query="man lifting", tenant_id=tenant_id)
    )

    assert _binding(agent)[:3] == (
        ["video", "document"],
        True,
        (adapter_id, registry.get_adapter(adapter_id).adapter_uri),
    )
    assert [
        (request["queries"], [q["instruction"] for q in request["questions"]])
        for request in services["sent"]
    ] == [
        (
            [f"{ROUTER_QUERY_PREFIX}man lifting"],
            [
                ROUTER_INSTRUCTION,
                STEPS_INSTRUCTION,
                WANTS_INSTRUCTION,
                FORM_INSTRUCTION,
                STEP_AGENT_INSTRUCTION,
            ],
        )
    ]
    assert _routed(out) == ("bound", "video", "simple", "search_agent")


async def test_code_and_wiki_queries_route_to_their_search_agents(
    config_manager, registry, services
):
    tenant_id = _tenant(config_manager, ("video", "code", "wiki"))
    _adapter(registry, tenant_id)
    services["sent"].clear()

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    code = await agent._process_impl(
        GatewayInput(query=CODE_QUERY, tenant_id=tenant_id)
    )
    wiki = await agent._process_impl(
        GatewayInput(query=WIKI_QUERY, tenant_id=tenant_id)
    )

    assert [
        [question["labels"] for question in request["questions"]]
        for request in services["sent"]
    ] == [
        [
            {source: ROUTER_CRITERIA[source] for source in ("video", "code", "wiki")},
            dict(STEPS_CRITERIA),
            dict(WANTS_CRITERIA),
            dict(FORM_CRITERIA),
            STEP_LABELS,
        ]
    ] * 2
    assert (_routed(code), _routed(wiki)) == (
        ("bound", "code", "simple", "code_search_agent"),
        ("bound", "wiki", "simple", "wiki_search_agent"),
    )
    assert (code.router_probabilities, wiki.router_probabilities) == (
        {"video": 0.01, "code": 0.96, "wiki": 0.01},
        {"video": 0.03, "code": 0.01, "wiki": 0.95},
    )


async def test_a_notes_only_tenant_searches_its_documents_without_the_router(
    config_manager, registry, services
):
    tenant_id = _tenant(config_manager, ("document",))
    services["sent"].clear()

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(
            query="what memory limit does the router sidecar get", tenant_id=tenant_id
        )
    )

    assert _binding(agent) == (["document"], True, None, None, None, None, None)
    assert services["sent"] == [
        _request(
            "what memory limit does the router sidecar get",
            _steps_question(),
            _wants_question(),
            _form_question(),
        )
    ]
    assert _routed(out) == ("single_source", "document", "simple", "document_agent")
    assert out.steps_decision == "one"


@pytest.mark.parametrize(
    "router, calibrated",
    [(True, False), (False, True)],
    ids=["uncalibrated-adapter", "router-turned-off"],
)
async def test_with_the_router_off_gliner_decides_among_the_tenants_sources(
    config_manager, registry, services, router, calibrated
):
    tenant_id = _tenant(config_manager, ("code", "wiki"), router=router)
    _adapter(registry, tenant_id, calibrated=calibrated)
    services["sent"].clear()

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    named = await agent._process_impl(
        GatewayInput(query="the wiki page about the reel", tenant_id=tenant_id)
    )
    unnamed = await agent._process_impl(
        GatewayInput(query="a yellow t", tenant_id=tenant_id)
    )

    assert _binding(agent) == (["code", "wiki"], router, None, None, None, None, None)
    assert services["sent"] == (
        [
            _request(
                "the wiki page about the reel",
                _steps_question(),
                _wants_question(),
                _form_question(),
            ),
            _request(
                "a yellow t", _steps_question(), _wants_question(), _form_question()
            ),
        ]
        if router
        else []
    )
    assert (named.steps_decision, unnamed.steps_decision) == (
        ("one", "one") if router else ("router_off", "router_off")
    )
    assert (_routed(named), _routed(unnamed)) == (
        ("router_off", "wiki", "simple", "wiki_search_agent"),
        ("router_off", "code", "simple", "code_search_agent"),
    )
    assert (named.next_source, unnamed.next_source) == (None, None)


async def test_a_dead_router_leaves_gliner_deciding_among_the_tenants_sources(
    config_manager, registry
):
    tenant_id = _tenant(config_manager, ("code", "wiki"))
    adapter_id = _adapter(registry, tenant_id)
    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    live = agent._router
    agent.set_router(
        RouterBinding(
            RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL),
            live.labels,
            live.adapter,
            live.bind,
            live.top2_floor,
            live.steps_adapter,
            live.wants_adapter,
        )
    )

    out = await agent._process_impl(
        GatewayInput(query="a yellow t", tenant_id=tenant_id)
    )

    assert live.adapter[0] == adapter_id
    assert _routed(out) == (
        "router_unavailable",
        "code",
        "simple",
        "code_search_agent",
    )
    assert (out.steps_decision, out.steps_several_probability) == (
        "router_unavailable",
        None,
    )


async def test_concurrent_tenants_each_route_over_their_own_sources(
    config_manager, registry, services
):
    first = _tenant(config_manager, ("video", "document"))
    second = _tenant(config_manager, ("video", "code", "wiki"))
    for tenant_id in (first, second):
        _adapter(registry, tenant_id)
    dispatcher = _dispatcher(config_manager, first, registry)
    agents = {
        tenant_id: await dispatcher._get_or_build_gateway_agent(tenant_id)
        for tenant_id in (first, second)
    }
    client = agents[first]._router.client
    classify = client.classify_questions
    barrier = threading.Barrier(12)
    entered = []

    def classify_together(*args):
        entered.append(args[0][0])
        barrier.wait(timeout=30)
        return classify(*args)

    client.classify_questions = classify_together
    services["sent"].clear()
    asked = [(first, "man lifting")] * 6 + [(second, CODE_QUERY)] * 6
    try:
        outs = await asyncio.gather(
            *(
                agents[tenant_id]._process_impl(
                    GatewayInput(query=query, tenant_id=tenant_id)
                )
                for tenant_id, query in asked
            )
        )
    finally:
        client.classify_questions = classify

    assert agents[second]._router.client is client
    assert len(entered) == 12
    assert sorted(
        (request["queries"][0], [tuple(q["labels"]) for q in request["questions"]])
        for request in services["sent"]
    ) == sorted(
        [
            (
                f"{ROUTER_QUERY_PREFIX}man lifting",
                [
                    ("video", "document"),
                    ("one", "several"),
                    ("answer", "items"),
                    ("report", "summary", "neither"),
                    tuple(STEP_LABELS),
                ],
            )
        ]
        * 6
        + [
            (
                f"{ROUTER_QUERY_PREFIX}{CODE_QUERY}",
                [
                    ("video", "code", "wiki"),
                    ("one", "several"),
                    ("answer", "items"),
                    ("report", "summary", "neither"),
                    tuple(STEP_LABELS),
                ],
            )
        ]
        * 6
    )
    assert [(out.modality, out.routed_to) for out in outs] == [
        ("video", "search_agent")
    ] * 6 + [("code", "code_search_agent")] * 6


async def test_a_tenant_without_its_own_adapter_routes_with_the_shared_one(
    config_manager, registry
):
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_router")
    shared_id = _adapter(registry, SYSTEM_TENANT_ID)
    try:
        tenant_id = _tenant(config_manager)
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
        True,
        (shared_id, shared.adapter_uri),
        0.9,
        0.3,
        None,
        None,
    )


async def test_every_tenant_is_asked_about_steps_and_wants_with_the_shared_adapters(
    config_manager, registry, services
):
    multi = _tenant(config_manager)
    single = _tenant(config_manager, ("video",))
    source_id = _adapter(registry, multi)
    source = (source_id, registry.get_adapter(source_id).adapter_uri)
    steps_id = _question_adapter(registry, "steps")
    steps = (steps_id, registry.get_adapter(steps_id).adapter_uri)
    wants_id = _question_adapter(registry, "wants")
    wants = (wants_id, registry.get_adapter(wants_id).adapter_uri)
    dispatcher = _dispatcher(config_manager, multi, registry)
    services["sent"].clear()
    try:
        agents = {
            tenant_id: await dispatcher._get_or_build_gateway_agent(tenant_id)
            for tenant_id in (multi, single)
        }
        outs = [
            await agents[tenant_id]._process_impl(
                GatewayInput(query="man lifting", tenant_id=tenant_id)
            )
            for tenant_id in (multi, single)
        ]
        sent = list(services["sent"])
        registry.deactivate_adapter(steps_id)
        registry.deactivate_adapter(wants_id)
        dispatcher._gateway_agents.get(multi).loaded_at = time.monotonic() - 10**6
        reloaded = await dispatcher._get_or_build_gateway_agent(multi)
    finally:
        registry.delete_adapter(steps_id)
        registry.delete_adapter(wants_id)

    assert (_binding(agents[single]), _binding(reloaded)[:3]) == (
        (["video"], True, None, None, None, steps, wants),
        (["video", "document"], True, source),
    )
    assert sent == [
        _request(
            "man lifting",
            _source_question(("video", "document"), source),
            _steps_question(steps),
            _wants_question(wants),
            _form_question(),
        ),
        _request(
            "man lifting",
            _steps_question(steps),
            _wants_question(wants),
            _form_question(),
        ),
    ]
    assert [(_routed(out), out.steps_decision) for out in outs] == [
        (("bound", "video", "simple", "search_agent"), "one"),
        (("single_source", "video", "simple", "search_agent"), "one"),
    ]
    assert reloaded is agents[multi]
    assert (reloaded._router.steps_adapter, reloaded._router.wants_adapter) == (
        None,
        None,
    )


@pytest.mark.parametrize(
    "trained_on, serves",
    [
        (SHIPPED_STEP_AGENTS, True),
        ({**SHIPPED_STEP_AGENTS, "retired_agent": "Did other work."}, True),
        ({**SHIPPED_STEP_AGENTS, "coding_agent": "Writes poems."}, False),
        (
            {k: v for k, v in SHIPPED_STEP_AGENTS.items() if k != "coding_agent"},
            False,
        ),
        (None, False),
    ],
    ids=["same", "one_more", "described_otherwise", "one_unknown", "unrecorded"],
)
async def test_the_step_adapter_serves_a_tenant_whose_agents_it_was_trained_on(
    config_manager, registry, services, trained_on, serves
):
    routed = _tenant(config_manager)
    _adapter(registry, routed)
    single = _tenant(config_manager, ("video",))
    step_id = _question_adapter(
        registry, "step_agent", {"step_agents": trained_on} if trained_on else {}
    )
    step = (step_id, registry.get_adapter(step_id).adapter_uri)
    dispatcher = _dispatcher(config_manager, routed, registry)
    services["sent"].clear()
    try:
        agents = [
            await dispatcher._get_or_build_gateway_agent(tenant_id)
            for tenant_id in (routed, single)
        ]
        out = await agents[1]._process_impl(
            GatewayInput(query="man lifting", tenant_id=single)
        )
        sent = list(services["sent"])
    finally:
        registry.delete_adapter(step_id)

    bound = step if serves else None
    assert [agent._router.step_adapter for agent in agents] == [bound, bound]
    assert [dict(agent._router.step_agents) for agent in agents] == [
        SHIPPED_STEP_AGENTS
    ] * 2
    assert [request["questions"][-1] for request in sent] == [
        {
            "instruction": STEP_AGENT_INSTRUCTION,
            "labels": STEP_LABELS,
            "adapter": _named(bound),
            "queries": [
                f"{ROUTER_QUERY_PREFIX}man lifting" if serves else "man lifting"
            ],
        }
    ]
    assert (out.step_decision, out.step_agent) == ("none", None)


async def test_a_single_source_tenant_routes_there_without_an_adapter(
    config_manager, registry
):
    tenant_id = _tenant(config_manager, ("video",))

    agent = await _dispatcher(
        config_manager, tenant_id, registry
    )._get_or_build_gateway_agent(tenant_id)
    out = await agent._process_impl(
        GatewayInput(query="a yellow t", tenant_id=tenant_id)
    )

    assert _binding(agent) == (["video"], True, None, None, None, None, None)
    assert _routed(out) == ("single_source", "video", "simple", "search_agent")
    assert (out.steps_decision, out.steps_several_probability) == ("one", 0.0)


async def test_an_unreadable_adapter_registry_fails_the_build_by_name(
    config_manager,
):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    tenant_id = _tenant(config_manager)
    dead = AdapterRegistry(
        store=VespaAdapterStore(backend_url="http://127.0.0.1", backend_port=29071)
    )

    with pytest.raises(AdapterLookupError) as caught:
        await _dispatcher(config_manager, tenant_id, dead)._get_or_build_gateway_agent(
            tenant_id
        )

    assert str(caught.value).startswith(
        f"adapter registry lookup failed for tenant {SYSTEM_TENANT_ID!r}, "
        "agent type 'gateway_steps': "
    )


async def test_a_reload_routes_with_a_newly_activated_adapter(config_manager, registry):
    tenant_id = _tenant(config_manager)
    first = _adapter(registry, tenant_id)
    dispatcher = _dispatcher(config_manager, tenant_id, registry)
    agent = await dispatcher._get_or_build_gateway_agent(tenant_id)
    second = _adapter(registry, tenant_id)
    dispatcher._gateway_agents.get(tenant_id).loaded_at = time.monotonic() - 10**6

    reloaded = await dispatcher._get_or_build_gateway_agent(tenant_id)

    assert reloaded is agent
    assert (first != second, agent._router.adapter[0]) == (True, second)


async def test_concurrent_tenants_share_one_router_client(config_manager, registry):
    tenants = [_tenant(config_manager) for _ in range(4)]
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
