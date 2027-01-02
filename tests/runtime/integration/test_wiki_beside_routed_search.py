"""A query the gateway routes to another source also searches the tenant's wiki.

A test-owned Vespa holds the tenants' config, schema registry and adapter
registry, the document windows fed through each tenant's ingestion backend with
the served text embedder, and the wiki pages the production WikiManager wrote
with the served text embedder. The router and GLiNER answer from recordings
through the production clients over HTTP.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import http.server
import json
import logging
import re
import socket
import threading
import time
import uuid
from pathlib import Path

import dspy
import httpx
import pytest
import requests
from fastapi import FastAPI

from cogniverse_agents.adapter_loader import ActiveAdapterResolver
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.models import semantic_embedder
from cogniverse_core.common.router_vocabulary import (
    FORM_INSTRUCTION,
    ROUTER_INSTRUCTION,
    ROUTER_QUERY_PREFIX,
    STEPS_INSTRUCTION,
    WANTS_INSTRUCTION,
)
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID, canonical_tenant_id
from cogniverse_core.conversation import ConversationStore
from cogniverse_core.query.encoders import EncoderUnavailableError
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    NoAgentServesRouteError,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
)
from cogniverse_runtime import job_executor
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import (
    CITABLE_WIKI_FILTERS,
    GROUNDING_SEARCH_TIMEOUT_KEY,
    ROUTE_AGENT_UNAVAILABLE,
    AgentDispatcher,
    document_search_target,
    fuse_hits,
)
from cogniverse_runtime.harness_turn import extract_answer_text
from cogniverse_runtime.routers import agents as agents_router
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.recorded_endpoints import (
    GLICLASS_MODEL,
    recorded_gliclass_router,
    recorded_gliner_client,
    registered_agent_service,
)
from tests.utils.shipped_agents import shipped_endpoint
from tests.utils.telegram_chat import bot_api, telegram_runtime, text_update
from tests.utils.vespa_docker import VespaDockerManager
from tests.utils.vespa_test_helpers import feed_text_documents

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

_REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = _REPO_ROOT / "configs" / "schemas"
_SHIPPED = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_PROFILES = _SHIPPED["backend"]["profiles"]

DOCUMENT_PROFILE = document_search_target(_SHIPPED["backend"], lambda schema: False)[
    "text_profile"
]
WIKI_PROFILE = _SHIPPED["backend"]["default_profiles"]["wiki"]["profile"]
DOCUMENT_SCHEMA = _PROFILES[DOCUMENT_PROFILE]["schema_name"]
WIKI_SCHEMA = _PROFILES[WIKI_PROFILE]["schema_name"]
DOCUMENT_SERVICE = _PROFILES[DOCUMENT_PROFILE]["inference_services"]["embedding"]
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _PROFILES.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}
SHIPPED_GROUNDING_BUDGET_S = _SHIPPED[GROUNDING_SEARCH_TIMEOUT_KEY]

ALPHA = "wikibeside:alpha"
BETA = "wikibeside:beta"
NO_WIKI = "wikibeside:nowiki"

DOC_QUERY = "which snow footage did we pick for the safety reel"
WIKI_QUERY = "what did the wiki record about the hive inspections"
SUMMARY_QUERY = "give me the gist of the safety reel footage choice"
REPORT_QUERY = "write up in full how the safety reel footage was chosen"
TORN_QUERY = "what was written down about dredging the northern berth"
# A question to answer, where the others describe items to find.
ASKED_QUERY = "why did we pick that snow footage for the safety reel"
ANSWERS = {
    f"{ROUTER_QUERY_PREFIX}{ASKED_QUERY}": {"document": 0.96, "wiki": 0.04},
    f"{ROUTER_QUERY_PREFIX}{TORN_QUERY}": {"document": 0.42, "wiki": 0.58},
    f"{ROUTER_QUERY_PREFIX}{DOC_QUERY}": {"document": 0.95, "wiki": 0.05},
    f"{ROUTER_QUERY_PREFIX}{WIKI_QUERY}": {"document": 0.04, "wiki": 0.96},
    f"{ROUTER_QUERY_PREFIX}{SUMMARY_QUERY}": {"document": 0.93, "wiki": 0.07},
    f"{ROUTER_QUERY_PREFIX}{REPORT_QUERY}": {"document": 0.94, "wiki": 0.06},
}
FORM = {
    f"{ROUTER_QUERY_PREFIX}{SUMMARY_QUERY}": {"summary": 0.82},
    f"{ROUTER_QUERY_PREFIX}{REPORT_QUERY}": {"report": 0.88},
}
WANTS = {f"{ROUTER_QUERY_PREFIX}{ASKED_QUERY}": 0.91}
THRESHOLDS = {
    "bind": 0.9,
    "top2_floor": 0.3,
    "holdout": 40,
    "bound": 30,
    "bound_right": 29,
    "top2": 6,
    "top2_right": 6,
}

ALPHA_DOCUMENTS = (
    {
        "id": "alpha_shot_list",
        "title": "Safety Reel Shot List",
        "text": (
            "Snow footage under review for the winter safety reel: a drone pass "
            "over the blizzard convoy, the avalanche control blast and the ski "
            "patrol sled descent."
        ),
    },
    {
        "id": "alpha_dredging",
        "title": "Harbour Dredging Survey",
        "text": (
            "The dredging survey recorded silt accumulation across the tidal "
            "basin and recommends removing sediment from the northern berth."
        ),
    },
)
# (query, response) of each session saved on purpose in the tenant's wiki;
# the first is the page that records the decision DOC_QUERY asks about.
ALPHA_PAGES = (
    (
        "which snow footage did we pick for the safety reel",
        "For the winter safety reel we picked the drone pass over the blizzard "
        "convoy; the avalanche control blast was dropped because its audio "
        "clipped.",
    ),
    (
        "how often are the hives inspected",
        "Hive inspections run every nine days in summer and stop once the "
        "colonies cluster for winter.",
    ),
    (
        "who signs off the harbour dredging budget",
        "The port engineer signs off the dredging budget after the silt survey "
        "is reviewed.",
    ),
)
BETA_DOCUMENTS = (
    {
        "id": "beta_poster_brief",
        "title": "Fundraiser Poster Brief",
        "text": (
            "Candidate photographs for the spring fundraiser poster: the "
            "lighthouse at dusk and the harbour market at noon."
        ),
    },
    {
        "id": "beta_tide_table",
        "title": "Tide Table Notes",
        "text": (
            "The tide table lists the high and low water times for the harbour "
            "on every day of the year."
        ),
    },
)
BETA_PAGES = (
    (
        "which photo did we choose for the fundraiser poster",
        "We chose the lighthouse photograph at dusk for the spring fundraiser poster.",
    ),
    (
        "when is the tide table printed",
        "The tide table is printed every March for the harbour office.",
    ),
)
# (query, answer) of a reply the dispatcher filed in the tenant's wiki: an
# earlier answer to DOC_QUERY, worded to match it better than any saved page.
ALPHA_FILED = (
    (
        DOC_QUERY,
        "We picked the drone pass over the blizzard convoy for the safety reel "
        "snow footage.",
    ),
)
BETA_FILED = (
    (
        DOC_QUERY,
        "No snow footage was picked for a safety reel; the poster uses a "
        "lighthouse photograph.",
    ),
)
NO_WIKI_DOCUMENTS = tuple(
    {**entry, "id": entry["id"].replace("alpha_", "nowiki_")}
    for entry in ALPHA_DOCUMENTS
)

# The key set of the gateway's reply for a document search, and for a wiki
# search, as the routed search alone returns them.
DOCUMENT_REPLY_KEYS = {
    "status",
    "agent",
    "message",
    "results_count",
    "results",
    "degraded_profiles",
    "span_id",
    "downstream_result",
    "gateway",
}
WIKI_REPLY_KEYS = {
    "status",
    "agent",
    "message",
    "results_count",
    "results",
    "profile",
    "profiles",
    "degraded_profiles",
    "query_rewrite",
    "search_mode",
    "modality",
    "span_id",
    "downstream_result",
    "gateway",
}
SUMMARY_REPLY_KEYS = {
    "status",
    "agent",
    "message",
    "grounding",
    "result",
    "downstream_result",
    "gateway",
}


@dataclasses.dataclass
class Stack:
    http_port: int
    config_manager: ConfigManager
    schema_loader: FilesystemSchemaLoader
    adapters: object
    embedder: object
    pages: dict
    filed: dict
    wiki_managers: object
    router_requests: list


def _doc_ids(hits) -> list:
    return [hit["document_id"] for hit in hits]


def _wiki_ids(hits) -> list:
    return [hit["id"] for hit in hits]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _adapter(adapters, tenant_id: str) -> None:
    adapter_id = adapters.register_adapter(
        tenant_id=tenant_id,
        name="gateway_router",
        version=uuid.uuid4().hex[:6],
        base_model=GLICLASS_MODEL,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=f"/adapters/{tenant_id}",
        agent_type="gateway_router",
        adapter_uri=f"s3://router-adapters/{tenant_id}/{uuid.uuid4().hex[:6]}",
        metrics={"router_thresholds": THRESHOLDS},
    )
    adapters.activate_adapter(adapter_id)


def _wait_for_documents(http_port: int, schema: str, count: int) -> None:
    """Block until ``schema`` answers a query with exactly ``count`` documents."""
    deadline = time.monotonic() + 60
    while True:
        response = requests.get(
            f"http://localhost:{http_port}/search/",
            params={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=10,
        )
        total = (
            response.json().get("root", {}).get("fields", {}).get("totalCount")
            if response.status_code == 200
            else None
        )
        if total == count:
            return
        if time.monotonic() > deadline:
            pytest.fail(f"{schema} holds {total} documents 60s after its feed")
        time.sleep(0.5)


@pytest.fixture(scope="module")
def services():
    with (
        recorded_gliclass_router(ANSWERS, form=FORM, wants=WANTS) as (router, asked),
        recorded_gliner_client(
            [], model_name=RoutingConfigUnified(tenant_id=ALPHA).gliner_model
        ) as gliner,
    ):
        yield {
            "router_url": router._url,
            "gliner_url": gliner._url,
            "router_requests": asked,
        }


@pytest.fixture(scope="module")
def beside_vespa():
    """A Vespa this module owns, carrying the metadata schemas."""
    from cogniverse_vespa.metadata_schemas import (
        create_adapter_registry_schema,
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package

    manager = VespaDockerManager()
    info = manager.start_container(f"wiki-beside-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        package = _shared_vespa_application_package(
            [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        manager.stop_container(info)


def _seed_tenant(
    stack_parts: dict, tenant_id: str, documents: tuple, pages: tuple, filed: tuple
) -> tuple:
    """The tenant's profiles, its deployed schemas, its documents fed through
    its ingestion backend, and its wiki sessions written by the production
    WikiManager: ``pages`` saved on purpose, ``filed`` filed as replies.
    Returns the saved pages' ids and the filed pages' ids, each in writing
    order."""
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (  # noqa: E501
        BackendFactory,
    )

    config_manager = stack_parts["config_manager"]
    names = [DOCUMENT_PROFILE] + ([WIKI_PROFILE] if pages else [])
    for name in names:
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(name, _PROFILES[name]), tenant_id=tenant_id
        )
    backend = BackendFactory.create(
        "vespa",
        tenant_id,
        {},
        config_manager=config_manager,
        schema_loader=stack_parts["schema_loader"],
    )
    backend.schema_registry.deploy_schemas(
        tenant_id, [_PROFILES[name]["schema_name"] for name in names]
    )
    safe = canonical_tenant_id(tenant_id).replace(":", "_")
    fed = feed_text_documents(
        backend_client=backend,
        schema_name=DOCUMENT_SCHEMA,
        inference_url=stack_parts["document_embedder_url"],
        documents=documents,
        corpus_id=f"{safe}_corpus",
    )
    assert (fed.documents_fed, fed.documents_processed, fed.errors) == (
        len(documents),
        len(documents),
        [],
    )
    page_ids, filed_ids = [], []
    if pages:
        wiki = stack_parts["wiki_managers"](tenant_id)
        page_ids = [
            wiki.save_session(
                query=query,
                response=response,
                entities=[],
                agent_name="summarizer_agent",
            ).doc_id
            for query, response in pages
        ]
        filed_ids = [
            wiki.file_answer(
                query=query,
                answer=answer,
                sources=[],
                agent_name="summarizer_agent",
            ).doc_id
            for query, answer in filed
        ]
    http_port = stack_parts["http_port"]
    _wait_for_documents(http_port, f"{DOCUMENT_SCHEMA}_{safe}", len(documents))
    if pages:
        # The sessions and the index page the last write rebuilt.
        _wait_for_documents(
            http_port, f"{WIKI_SCHEMA}_{safe}", len(pages) + len(filed) + 1
        )
    return page_ids, filed_ids


@pytest.fixture(scope="module")
def stack(beside_vespa, services, text_embedder_url, served_semantic_embedder):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_runtime.main import build_wiki_manager_factory
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    http_port = beside_vespa["http_port"]
    BackendRegistry.clear_instances()
    config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            inference_service_urls={
                **_SERVICE_URLS,
                DOCUMENT_SERVICE: text_embedder_url,
                "gliclass": services["router_url"],
                "gliner": services["gliner_url"],
            },
        )
    )
    schema_loader = FilesystemSchemaLoader(SCHEMAS_DIR)
    previous = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    adapters = AdapterRegistry(
        store=VespaAdapterStore(backend_url="http://localhost", backend_port=http_port)
    )

    def resolve_wiki_backend():
        return BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id=SYSTEM_TENANT_ID,
            config={"backend": {"url": "http://localhost", "port": http_port}},
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

    stack_parts = {
        "http_port": http_port,
        "config_manager": config_manager,
        "schema_loader": schema_loader,
        "document_embedder_url": text_embedder_url,
        "wiki_managers": build_wiki_manager_factory(
            resolve_wiki_backend,
            get_config(SYSTEM_TENANT_ID, config_manager),
            config_manager,
        ),
    }
    try:
        seeded = {
            tenant_id: _seed_tenant(
                stack_parts, tenant_id, documents, tenant_pages, tenant_filed
            )
            for tenant_id, documents, tenant_pages, tenant_filed in (
                (ALPHA, ALPHA_DOCUMENTS, ALPHA_PAGES, ALPHA_FILED),
                (BETA, BETA_DOCUMENTS, BETA_PAGES, BETA_FILED),
                (NO_WIKI, NO_WIKI_DOCUMENTS, (), ()),
            )
        }
        for tenant_id in (ALPHA, BETA):
            _adapter(adapters, tenant_id)
        yield Stack(
            http_port=http_port,
            config_manager=config_manager,
            schema_loader=schema_loader,
            adapters=adapters,
            embedder=served_semantic_embedder,
            pages={tenant_id: saved for tenant_id, (saved, _) in seeded.items()},
            filed={tenant_id: filed for tenant_id, (_, filed) in seeded.items()},
            wiki_managers=stack_parts["wiki_managers"],
            router_requests=services["router_requests"],
        )
    finally:
        tenant_manager.set_config_manager(previous[0])
        tenant_manager.set_schema_loader(previous[1])
        BackendRegistry.clear_instances()


SERVED_AGENTS = (
    "gateway_agent",
    "search_plan_agent",
    "cited_answer_agent",
    "document_agent",
    "wiki_search_agent",
    "summarizer_agent",
    "detailed_report_agent",
)


def _dispatcher(
    stack: Stack, dispatcher_cls=AgentDispatcher, store=None, agents=SERVED_AGENTS
) -> AgentDispatcher:
    """A dispatcher serving the shipped ``agents``, its registry sharing the
    registrations in ``store``."""
    registry = AgentRegistry(
        tenant_id=ALPHA, config_manager=stack.config_manager, store=store
    )
    for name in agents:
        registry.register_agent(shipped_endpoint(name))
    dispatcher = dispatcher_cls(
        agent_registry=registry,
        config_manager=stack.config_manager,
        schema_loader=stack.schema_loader,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: stack.adapters, ttl_s=0.0
    )
    return dispatcher


class _RecordingDispatcher(AgentDispatcher):
    """Records each search it runs: (tenant, source, agent, top_k)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.searches: list = []

    async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
        self.searches.append(
            (tenant_id, kwargs.get("modality"), kwargs.get("agent_name"), top_k)
        )
        return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

    async def _execute_document_search_task(self, query, tenant_id, top_k):
        self.searches.append((tenant_id, "document", "document_agent", top_k))
        return await super()._execute_document_search_task(query, tenant_id, top_k)


class _StubEncoderService(http.server.BaseHTTPRequestHandler):
    """Answers every request with ``delay_s`` and then a 503."""

    delay_s = 0.0

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        time.sleep(type(self).delay_s)
        self.send_response(503)
        self.end_headers()
        self.wfile.write(b"encoder unavailable")

    def log_message(self, *args):
        return


@contextlib.contextmanager
def _encoder_service(delay_s: float):
    handler = type("_Stub", (_StubEncoderService,), {"delay_s": delay_s})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _embedder_at(url: str, served):
    """The wiki's query embedder served at ``url`` for the block."""
    semantic_embedder.configure_semantic_embedder_defaults(
        remote_url=url, model_name=served.model_id
    )
    try:
        yield
    finally:
        semantic_embedder.configure_semantic_embedder_defaults(
            remote_url=served.base_url, model_name=served.model_id
        )
        semantic_embedder.reset_semantic_embedder_cache()


@contextlib.contextmanager
def _inference_at(config_manager: ConfigManager, service: str, url: str):
    """The inference ``service`` served at ``url`` for the block."""
    original = config_manager.get_system_config()
    config_manager.set_system_config(
        dataclasses.replace(
            original,
            inference_service_urls={
                **original.inference_service_urls,
                service: url,
            },
        )
    )
    try:
        yield
    finally:
        config_manager.set_system_config(original)


def _grounding_budget(monkeypatch, tmp_path: Path, budget_s: float) -> None:
    """Serve the session's config with ``budget_s`` as the grounding budget."""
    import os

    source = Path(os.environ["COGNIVERSE_CONFIG"])
    blob = json.loads(source.read_text())
    blob[GROUNDING_SEARCH_TIMEOUT_KEY] = budget_s
    path = tmp_path / "config.json"
    path.write_text(json.dumps(blob))
    (tmp_path / "schemas").symlink_to(SCHEMAS_DIR, target_is_directory=True)
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))


def _wiki_warnings(caplog) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.agent_dispatcher"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith("Wiki search")
    ]


# A hit's scores, and how far apart two searches of one query may put them:
# the served embedder's vector for a text differs in its last digits with the
# requests it shares a batch with.
_SCORE_KEYS = ("relevance_score", "score", "value")
SCORE_REPEATABILITY = 1e-3


def _served(expected, key=None):
    """``expected`` with each score a search computed held to within
    ``SCORE_REPEATABILITY`` of it; everything else compares exactly."""
    if isinstance(expected, dict):
        return {name: _served(value, name) for name, value in expected.items()}
    if isinstance(expected, list):
        return [_served(value) for value in expected]
    if key in _SCORE_KEYS and isinstance(expected, float):
        return pytest.approx(expected, abs=SCORE_REPEATABILITY)
    return expected


async def test_a_query_routed_to_documents_also_reads_the_wiki(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    documents = await dispatcher._execute_document_search_task(DOC_QUERY, ALPHA, 10)
    wiki = await dispatcher._execute_search_task(
        DOC_QUERY,
        ALPHA,
        3,
        modality="wiki",
        agent_name="wiki_search_agent",
        filters=CITABLE_WIKI_FILTERS,
    )
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)

    decision, hives, dredging = stack.pages[ALPHA]
    assert set(reply) == DOCUMENT_REPLY_KEYS | {"wiki"}
    assert (reply["agent"], reply["gateway"]["routed_to"]) == (
        "gateway_agent",
        "document_agent",
    )
    assert _doc_ids(reply["results"]) == ["alpha_shot_list", "alpha_dredging"]
    assert reply["downstream_result"] == _served(documents)
    assert reply["results"] == reply["downstream_result"]["results"]
    assert reply["wiki"] == {
        "agent": "wiki_search_agent",
        "profile": WIKI_PROFILE,
        "results": _served(wiki["results"]),
        "results_count": 3,
    }
    # The three slots hold the pages saved on purpose: the filed earlier answer
    # to this query, which matches it best, and the index page are left out.
    found = _wiki_ids(reply["wiki"]["results"])
    assert (found[0], sorted(found[1:])) == (decision, sorted([hives, dredging]))
    assert sorted(dispatcher.searches) == [
        (ALPHA, "document", "document_agent", 10),
        (ALPHA, "wiki", "wiki_search_agent", 3),
    ]


async def test_a_wiki_search_held_to_citable_pages_leaves_filed_ones_out_at_any_depth(
    stack,
):
    dispatcher = _dispatcher(stack)
    (filed,) = stack.filed[ALPHA]

    beside = await dispatcher._search_beside("wiki", DOC_QUERY, ALPHA, 10, None, {})
    unheld = await dispatcher._execute_search_task(
        DOC_QUERY, ALPHA, 10, modality="wiki", agent_name="wiki_search_agent"
    )

    decision, hives, dredging = stack.pages[ALPHA]
    found = _wiki_ids(beside["results"])
    assert (found[0], sorted(found[1:])) == (decision, sorted([hives, dredging]))
    # The same search without the hold finds the filed answer and the index
    # page too, ranked below every saved page although the filed answer
    # matches the query best: each origin's tier adds 1000000 to the match.
    everything = _wiki_ids(unheld["results"])
    assert (everything[0], sorted(everything[1:3]), everything[3:]) == (
        decision,
        sorted([hives, dredging]),
        [filed, "wiki_index_wikibeside_alpha"],
    )
    match = {hit["id"]: hit["score"] % 1_000_000 for hit in unheld["results"]}
    assert max(match, key=match.get) == filed


async def test_a_query_routed_to_the_wiki_searches_it_once(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    wiki = await dispatcher._execute_search_task(
        WIKI_QUERY, ALPHA, 10, modality="wiki", agent_name="wiki_search_agent"
    )
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(WIKI_QUERY, {}, ALPHA)

    assert set(reply) == WIKI_REPLY_KEYS
    assert reply["gateway"]["routed_to"] == "wiki_search_agent"
    assert dispatcher.searches == [(ALPHA, "wiki", "wiki_search_agent", 10)]
    assert reply["results"] == _served(wiki["results"])
    # A query routed to the wiki finds every page: the pages saved on purpose
    # first, then the filed answer, then the index page.
    decision, hives, dredging = stack.pages[ALPHA]
    found = _wiki_ids(reply["results"])
    assert (found[0], sorted(found[1:3]), found[3:]) == (
        hives,
        sorted([decision, dredging]),
        [*stack.filed[ALPHA], "wiki_index_wikibeside_alpha"],
    )


async def test_a_wiki_query_the_router_did_not_bind_also_reads_the_documents(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    wiki = await dispatcher._execute_search_task(
        TORN_QUERY, ALPHA, 10, modality="wiki", agent_name="wiki_search_agent"
    )
    documents = await dispatcher._execute_document_search_task(TORN_QUERY, ALPHA, 10)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(TORN_QUERY, {}, ALPHA)

    assert set(reply) == WIKI_REPLY_KEYS | {"searched_with"}
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "top2",
        "wiki_search_agent",
    )
    assert sorted(dispatcher.searches) == [
        (ALPHA, "document", "document_agent", 10),
        (ALPHA, "wiki", "wiki_search_agent", 10),
    ]
    assert [
        (paired["source"], _doc_ids(paired["results"]))
        for paired in reply["searched_with"]
    ] == [("document", ["alpha_dredging", "alpha_shot_list"])]
    assert reply["results"] == _served(
        fuse_hits([("wiki", wiki), ("document", documents)], 10)
    )
    assert reply["downstream_result"] == _served(wiki)


async def test_a_tenant_without_a_wiki_gets_the_routed_reply_alone(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    documents = await dispatcher._execute_document_search_task(DOC_QUERY, NO_WIKI, 10)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, NO_WIKI)

    assert set(reply) == DOCUMENT_REPLY_KEYS
    assert reply["degraded_profiles"] == []
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "single_source",
        "document_agent",
    )
    assert dispatcher.searches == [(NO_WIKI, "document", "document_agent", 10)]
    assert _doc_ids(reply["results"]) == ["nowiki_shot_list", "nowiki_dredging"]
    assert reply["downstream_result"] == documents


async def test_a_failed_wiki_search_is_named_beside_the_routed_hits(stack, caplog):
    dispatcher = _dispatcher(stack)
    documents = await dispatcher._execute_document_search_task(DOC_QUERY, ALPHA, 10)

    with _encoder_service(delay_s=0.0) as stub, _embedder_at(stub, stack.embedder):
        reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)

    reason = (
        "wiki search failed: EncoderUnavailableError: Query encoder for profile "
        f"'{WIKI_PROFILE}' is unavailable — inference service "
        f"'{DOCUMENT_SERVICE}' did not serve the request: HTTPError"
    )
    assert reply["wiki"] == {"degraded": reason}
    assert set(reply) == DOCUMENT_REPLY_KEYS | {"wiki"}
    assert _doc_ids(reply["results"]) == ["alpha_shot_list", "alpha_dredging"]
    assert reply["downstream_result"] == documents
    assert _wiki_warnings(caplog) == [
        f"Wiki search beside the routed source degraded for tenant {ALPHA}: {reason}"
    ]


async def test_a_wiki_search_past_its_budget_is_named_and_left_behind(
    stack, monkeypatch, tmp_path
):
    budget_s = 2.0
    _grounding_budget(monkeypatch, tmp_path, budget_s)
    dispatcher = _dispatcher(stack)
    documents = await dispatcher._execute_document_search_task(DOC_QUERY, ALPHA, 10)

    with (
        _encoder_service(delay_s=budget_s + 2.0) as stub,
        _embedder_at(stub, stack.embedder),
    ):
        started = time.perf_counter()
        reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
        elapsed = time.perf_counter() - started

    assert reply["wiki"] == {"degraded": "wiki search timed out after 2 s"}
    assert _doc_ids(reply["results"]) == ["alpha_shot_list", "alpha_dredging"]
    assert reply["downstream_result"] == documents
    assert budget_s <= elapsed < budget_s + 1.5, (
        f"a {budget_s}s wiki budget returned in {elapsed:.2f}s"
    )


async def test_a_failed_routed_search_raises_and_cancels_the_wiki_search(stack):
    hold_s = 20.0
    entered = asyncio.Event()
    outcomes = []

    class _HeldWikiDispatcher(AgentDispatcher):
        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            entered.set()
            try:
                await asyncio.sleep(hold_s)
            except asyncio.CancelledError:
                outcomes.append("cancelled")
                raise
            outcomes.append("finished")
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

        async def _execute_downstream_agent(self, *args, **kwargs):
            await asyncio.wait_for(entered.wait(), timeout=10)
            return await super()._execute_downstream_agent(*args, **kwargs)

    dead = f"http://127.0.0.1:{_free_port()}"
    with _inference_at(stack.config_manager, DOCUMENT_SERVICE, dead):
        dispatcher = _dispatcher(stack, _HeldWikiDispatcher)
        started = time.perf_counter()
        with pytest.raises(EncoderUnavailableError) as raised:
            await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
        elapsed = time.perf_counter() - started

    # What follows is the HTTP client's own wording of the refused connection.
    told, _, _ = str(raised.value).partition(": HTTPConnectionPool(")
    assert (raised.value.service, told) == (
        DOCUMENT_SERVICE,
        f"Query encoder for profile '{DOCUMENT_PROFILE}' is unavailable — "
        f"inference service '{DOCUMENT_SERVICE}' at {dead} did not serve the "
        f"request: InferenceServiceUnavailableError: {DOCUMENT_SERVICE} at {dead} "
        "did not answer: ConnectionError",
    )
    assert outcomes == ["cancelled"]
    assert elapsed < hold_s


async def test_a_config_store_outage_fails_the_call_before_any_search(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    # Builds the tenant's gateway and rails, so the next call's first store
    # read is the agents the tenant's routing configuration names.
    await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
    dispatcher.searches.clear()
    dead_port = _free_port()
    dispatcher._config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://127.0.0.1", backend_port=dead_port)
    )

    with pytest.raises(ConfigStoreUnavailableError) as raised:
        await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)

    message = str(raised.value)
    assert message.startswith(
        "Failed to read Vespa config document after 5 attempts over "
    ), message
    assert (
        f"ConnectionError: HTTPConnectionPool(host='127.0.0.1', port={dead_port}): "
        "Max retries exceeded with url: /document/v1/config_version_counter/"
        "config_metadata/docid/wikibeside%3Aalpha%3Arouting%3Agateway_agent%3A"
        "routing_config "
    ) in message
    assert dispatcher.searches == []


async def test_the_routed_search_and_the_wiki_search_run_together(stack):
    delay_s = 2.0
    barrier = asyncio.Barrier(2)
    met = []

    class _PairedDispatcher(AgentDispatcher):
        armed = False

        async def _meet(self, leg: str) -> None:
            if self.armed:
                await asyncio.wait_for(barrier.wait(), timeout=10)
                met.append(leg)
                await asyncio.sleep(delay_s)

        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            await self._meet("wiki")
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

        async def _execute_downstream_agent(self, *args, **kwargs):
            await self._meet("routed")
            return await super()._execute_downstream_agent(*args, **kwargs)

    dispatcher = _dispatcher(stack, _PairedDispatcher)
    # Builds the tenant's gateway and search agents before the legs are timed.
    warm = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
    dispatcher.armed = True

    started = time.perf_counter()
    reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
    elapsed = time.perf_counter() - started

    assert sorted(met) == ["routed", "wiki"]
    assert delay_s <= elapsed < 2 * delay_s, (
        f"two legs each held {delay_s}s returned in {elapsed:.2f}s"
    )
    assert (_doc_ids(reply["results"]), reply["wiki"]) == (
        ["alpha_shot_list", "alpha_dredging"],
        _served(warm["wiki"]),
    )


async def test_concurrent_gateway_calls_each_read_their_own_tenants_wiki(stack):
    per_tenant = 4
    barrier = asyncio.Barrier(2 * per_tenant)

    class _AllInFlightDispatcher(AgentDispatcher):
        armed = False

        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            if self.armed:
                await asyncio.wait_for(barrier.wait(), timeout=30)
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

    dispatcher = _dispatcher(stack, _AllInFlightDispatcher)
    alone = {}
    for tenant_id in (ALPHA, BETA):
        documents = await dispatcher._execute_document_search_task(
            DOC_QUERY, tenant_id, 10
        )
        wiki = await dispatcher._execute_search_task(
            DOC_QUERY,
            tenant_id,
            3,
            modality="wiki",
            agent_name="wiki_search_agent",
            filters=CITABLE_WIKI_FILTERS,
        )
        alone[tenant_id] = (_doc_ids(documents["results"]), _wiki_ids(wiki["results"]))
    dispatcher.armed = True

    tenants = [ALPHA, BETA] * per_tenant
    replies = await asyncio.gather(
        *(
            dispatcher._execute_gateway_task(DOC_QUERY, {}, tenant_id)
            for tenant_id in tenants
        )
    )

    assert [
        (_doc_ids(reply["results"]), _wiki_ids(reply["wiki"]["results"]))
        for reply in replies
    ] == [alone[tenant_id] for tenant_id in tenants]
    alpha_decision, alpha_hives, alpha_dredging = stack.pages[ALPHA]
    beta_poster, beta_tides = stack.pages[BETA]
    assert (sorted(alone[ALPHA][0]), alone[ALPHA][1][0]) == (
        ["alpha_dredging", "alpha_shot_list"],
        alpha_decision,
    )
    assert sorted(alone[BETA][0]) == ["beta_poster_brief", "beta_tide_table"]
    assert sorted(alone[BETA][1]) == sorted([beta_poster, beta_tides])


async def test_a_summary_for_a_wiki_tenant_grounds_on_the_routed_source_and_the_wiki(
    stack, ensure_served_llms
):
    from cogniverse_runtime.main import preload_served_context_windows
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    preload_served_context_windows(
        get_config(
            tenant_id=ALPHA, config_manager=stack.config_manager
        ).get_llm_config(),
        stack.config_manager.get_system_config().inference_service_urls,
    )
    dispatcher = _dispatcher(stack)

    reply = await dispatcher._execute_gateway_task(SUMMARY_QUERY, {}, ALPHA)

    assert set(reply) == SUMMARY_REPLY_KEYS
    assert (
        reply["gateway"]["complexity"],
        reply["gateway"]["generation_type"],
        reply["gateway"]["routed_to"],
    ) == ("simple", "summary", "summarizer_agent")
    grounding = reply["grounding"]
    assert (
        grounding["modalities"],
        grounding["profiles"],
        grounding["degraded_profiles"],
        grounding["undeployed_profiles"],
        grounding["result_count"],
    ) == (
        ["document", "wiki"],
        [DOCUMENT_PROFILE, WIKI_PROFILE],
        [],
        [],
        # Every document window, and every wiki session with the index page.
        len(ALPHA_DOCUMENTS) + len(ALPHA_PAGES) + len(ALPHA_FILED) + 1,
    )


# Three prior exchanges put the dispatch at turn 4, the wiki's auto-file
# threshold for an agent that is not on its always-file list.
PRIOR_TURNS = (
    ("which hive frames need replacing", "Frames 3 and 7 need replacing."),
    ("when is the next hive inspection", "The next inspection is on Thursday."),
    ("who keeps the apiary log", "The beekeeper on duty keeps the apiary log."),
)


def _wait_feedable(http_port: int, schema: str) -> None:
    """Block until ``schema`` accepts document reads (activation finished)."""
    deadline = time.monotonic() + 60
    while True:
        try:
            response = requests.get(
                f"http://localhost:{http_port}/document/v1/{schema}/{schema}"
                "/docid/__readiness__",
                timeout=5,
            )
            if response.status_code in (200, 404):
                return
        except requests.RequestException:
            pass
        if time.monotonic() > deadline:
            pytest.fail(f"{schema} did not become feedable within 60s")
        time.sleep(1)


async def test_a_listed_reply_is_not_filed_and_the_turn_keeps_the_wiki_section(
    stack, conversation_ledger, ensure_served_llms, monkeypatch
):
    from cogniverse_core.memory.manager import (
        Mem0MemoryManager,
        affirm_memory_profile,
    )
    from cogniverse_runtime.routers import wiki as wiki_router
    from tests.fixtures.llm import make_dspy_lm, wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    dspy.configure(lm=make_dspy_lm())
    # Conversation turns are written with infer=False and read back by
    # filter, so the store never calls its LM; its endpoint is a closed port.
    # The runtime affirms the memory profile at startup.
    affirm_memory_profile(stack.config_manager)
    memory = Mem0MemoryManager(tenant_id=ALPHA)
    memory.initialize(
        backend_host="http://localhost",
        backend_port=stack.http_port,
        backend_config_port=stack.http_port + 10991,
        llm_model="openai/no-llm",
        embedding_model=stack.embedder.model_id,
        llm_base_url=f"http://127.0.0.1:{_free_port()}/v1",
        embedder_base_url=stack.embedder.base_url,
        config_manager=stack.config_manager,
        schema_loader=stack.schema_loader,
        auto_create_schema=True,
    )
    safe = canonical_tenant_id(ALPHA).replace(":", "_")
    for schema in (f"agent_memories_{safe}", f"provenance_{safe}"):
        _wait_feedable(stack.http_port, schema)
    conversations = ConversationStore(memory, ALPHA)
    monkeypatch.setattr(wiki_router, "_wiki_manager_factory", stack.wiki_managers)
    dispatcher = _dispatcher(stack)
    dispatcher.set_conversation_ledger(conversation_ledger)
    dispatcher._conversation_store_factory = lambda tenant_id: conversations
    context_id = f"wiki-beside-{uuid.uuid4().hex}"
    for query, answer in PRIOR_TURNS:
        await (
            await dispatcher.record_conversation_turn(
                ALPHA, context_id, query, {"answer": answer}
            )
        )
    wiki = stack.wiki_managers(ALPHA)
    filed = []
    try:
        reply = await dispatcher.dispatch(
            "gateway_agent",
            DOC_QUERY,
            context={"tenant_id": ALPHA, "context_id": context_id},
        )
        while dispatcher._background_tasks:
            await asyncio.gather(*list(dispatcher._background_tasks))
        assert await dispatcher.drain_conversation_saves() is True

        deadline = time.monotonic() + 30
        while True:
            filed = [
                page
                for page in wiki._list_pages()
                if page.get("page_type") == "session"
                and page.get("agent_used") == "gateway_agent"
            ]
            turns = conversations.get_history(context_id, max_turns=None)
            if len(turns) == 2 * len(PRIOR_TURNS) + 2:
                break
            if time.monotonic() > deadline:
                break
            await asyncio.sleep(0.5)
    finally:
        for page in filed:
            wiki.delete_page(page["doc_id"])
        Mem0MemoryManager._instances.clear()

    routed_answer = extract_answer_text(reply["downstream_result"])
    head, separator, section = reply["answer"].partition("\n\nFrom the wiki:\n")
    assert (head, separator) == (routed_answer, "\n\nFrom the wiki:\n")
    assert [line.split(": ", 1)[0] for line in section.split("\n")] == [
        f"- {hit['metadata']['title']}" for hit in reply["wiki"]["results"]
    ]
    # The reply lists what it found and writes no answer, so nothing is filed.
    assert "written" not in reply
    assert filed == []
    assert turns[-2:] == [
        {"role": "user", "content": DOC_QUERY},
        {"role": "assistant", "content": reply["answer"]},
    ]


NOTES = "notes_agent"
BRIEF = "brief_agent"
DOCUMENT_SEARCH = "document:raw_results"
NOTES_REPLY = {
    "status": "success",
    "agent": NOTES,
    "message": "Found 1 results",
    "results_count": 1,
    "results": [
        {
            "document_id": "note-7",
            "content": "Reel 12 holds the snow footage picked for the safety reel.",
            "score": 0.91,
        }
    ],
}
BRIEF_REPLY = {
    "status": "success",
    "agent": BRIEF,
    "message": "Wrote from 2 documents",
    "result": {"result": "Reel 12 was picked for its clear ridge line."},
}
GHOST_NOT_SERVED = (
    "ghost_agent does not serve document:raw_results; routed to document_agent"
)


def _elsewhere(url: str, name: str, capability: str) -> AgentEndpoint:
    """An agent served at ``url`` for a tenant's documents."""
    return AgentEndpoint(
        name=name,
        url=url,
        capabilities=[capability],
        modalities=["document"],
        process_endpoint="/tasks/send",
        timeout=20,
    )


def _answering(reply: dict):
    return 200, json.dumps(reply).encode()


@contextlib.contextmanager
def _prefers(stack: Stack, tenant_id: str, route_agents: dict):
    """``tenant_id``'s routing configuration names ``route_agents``."""
    routing = stack.config_manager.get_routing_config(tenant_id)
    stack.config_manager.set_routing_config(
        dataclasses.replace(routing, route_agents=dict(route_agents))
    )
    try:
        yield
    finally:
        stack.config_manager.set_routing_config(
            dataclasses.replace(
                stack.config_manager.get_routing_config(tenant_id), route_agents={}
            )
        )


def _built_in_search(tenant_id: str) -> list:
    return [
        (tenant_id, "document", "document_agent", 10),
        (tenant_id, "wiki", "wiki_search_agent", 3),
    ]


async def test_the_agent_a_tenant_prefers_answers_its_document_queries(
    stack, registrations
):
    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(_elsewhere(url, NOTES, "retrieval"))
        try:
            with (
                _prefers(stack, ALPHA, {DOCUMENT_SEARCH: NOTES}),
                collecting_degradations() as collected,
            ):
                preferred = await dispatcher._execute_gateway_task(
                    DOC_QUERY, {"session_id": "sess-7"}, ALPHA
                )
                asked = list(dispatcher.searches)
                other = await dispatcher._execute_gateway_task(DOC_QUERY, {}, BETA)
            dispatcher.searches.clear()
            unpreferred = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
        finally:
            await dispatcher.close_registered_agent_calls()

    assert (preferred["agent"], preferred["gateway"]["routed_to"]) == (
        "gateway_agent",
        NOTES,
    )
    assert preferred["downstream_result"] == NOTES_REPLY
    assert preferred["results"] == NOTES_REPLY["results"]
    assert _wiki_ids(preferred["wiki"]["results"])[0] == stack.pages[ALPHA][0]
    assert [request["body"] for request in requests] == [
        {
            "agent_name": NOTES,
            "query": DOC_QUERY,
            "context": {
                "session_id": "sess-7",
                "detected_modalities": ["document"],
                "tenant_id": ALPHA,
                "top_k": 10,
                "modality": "document",
            },
        }
    ]
    # The built-in document search did not run for the tenant that prefers
    # the registered agent.
    assert asked == [(ALPHA, "wiki", "wiki_search_agent", 3)]
    assert (other["gateway"]["routed_to"], sorted(_doc_ids(other["results"]))) == (
        "document_agent",
        ["beta_poster_brief", "beta_tide_table"],
    )
    assert (
        unpreferred["gateway"]["routed_to"],
        _doc_ids(unpreferred["results"]),
        sorted(dispatcher.searches),
    ) == (
        "document_agent",
        ["alpha_shot_list", "alpha_dredging"],
        _built_in_search(ALPHA),
    )
    assert collected == []


async def test_route_agents_saved_over_http_route_the_tenants_next_request(
    stack, registrations, config_change_events
):
    from cogniverse_runtime.routers import admin, config_entries

    app = FastAPI()
    app.include_router(config_entries.router, prefix="/admin")
    app.dependency_overrides[admin.get_config_manager_dependency] = lambda: (
        stack.config_manager
    )
    section = "/admin/config/sections/routing"

    async def routing(client, tenant_id: str) -> dict:
        read = await client.get(section, params={"tenant_id": tenant_id})
        assert read.status_code == 200, read.text
        return read.json()

    async def save(client, route_agents: dict):
        return await client.put(
            section,
            json={
                "tenant_id": ALPHA,
                "version": (await routing(client, ALPHA))["version"],
                "value": {"route_agents": route_agents},
            },
        )

    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(_elsewhere(url, NOTES, "retrieval"))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime"
        ) as client:
            try:
                saved = await save(client, {DOCUMENT_SEARCH: NOTES})
                read = [
                    (await routing(client, tenant))["value"]["route_agents"]
                    for tenant in (ALPHA, BETA)
                ]
                preferred = await dispatcher._execute_gateway_task(
                    DOC_QUERY, {"session_id": "sess-7"}, ALPHA
                )
                other = await dispatcher._execute_gateway_task(DOC_QUERY, {}, BETA)
                cleared = await save(client, {})
                unpreferred = await dispatcher._execute_gateway_task(
                    DOC_QUERY, {}, ALPHA
                )
            finally:
                stack.config_manager.set_routing_config(
                    dataclasses.replace(
                        stack.config_manager.get_routing_config(ALPHA),
                        route_agents={},
                    )
                )
                await dispatcher.close_registered_agent_calls()

    assert (saved.status_code, saved.json()["value"]["route_agents"]) == (
        200,
        {DOCUMENT_SEARCH: NOTES},
    )
    assert read == [{DOCUMENT_SEARCH: NOTES}, {}]
    assert (preferred["gateway"]["routed_to"], preferred["results"]) == (
        NOTES,
        NOTES_REPLY["results"],
    )
    assert [request["body"] for request in requests] == [
        {
            "agent_name": NOTES,
            "query": DOC_QUERY,
            "context": {
                "session_id": "sess-7",
                "detected_modalities": ["document"],
                "tenant_id": ALPHA,
                "top_k": 10,
                "modality": "document",
            },
        }
    ]
    assert (other["gateway"]["routed_to"], sorted(_doc_ids(other["results"]))) == (
        "document_agent",
        ["beta_poster_brief", "beta_tide_table"],
    )
    assert (cleared.status_code, cleared.json()["value"]["route_agents"]) == (200, {})
    assert (unpreferred["gateway"]["routed_to"], _doc_ids(unpreferred["results"])) == (
        "document_agent",
        ["alpha_shot_list", "alpha_dredging"],
    )


async def test_a_registered_agent_serves_the_route_of_a_disabled_built_in(
    stack, registrations, monkeypatch, tmp_path
):
    import os

    blob = json.loads(Path(os.environ["COGNIVERSE_CONFIG"]).read_text())
    blob["agents"]["document_agent"]["enabled"] = False
    (tmp_path / "config.json").write_text(json.dumps(blob))
    (tmp_path / "schemas").symlink_to(SCHEMAS_DIR, target_is_directory=True)
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(tmp_path / "config.json"))

    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(_elsewhere(url, NOTES, "retrieval"))
        try:
            reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
        finally:
            await dispatcher.close_registered_agent_calls()

    assert (reply["gateway"]["routed_to"], reply["results"]) == (
        NOTES,
        NOTES_REPLY["results"],
    )
    assert [request["body"]["agent_name"] for request in requests] == [NOTES]
    assert dispatcher.searches == [(ALPHA, "wiki", "wiki_search_agent", 3)]


async def test_a_preferred_agent_that_is_not_registered_falls_back_and_is_named(
    stack, caplog
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with (
        _prefers(stack, ALPHA, {DOCUMENT_SEARCH: "ghost_agent"}),
        caplog.at_level(logging.WARNING, logger="cogniverse_runtime.agent_dispatcher"),
        collecting_degradations() as collected,
    ):
        reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)

    assert (reply["gateway"]["routed_to"], _doc_ids(reply["results"])) == (
        "document_agent",
        ["alpha_shot_list", "alpha_dredging"],
    )
    assert sorted(dispatcher.searches) == _built_in_search(ALPHA)
    assert collected == [Degradation(ROUTE_AGENT_UNAVAILABLE, GHOST_NOT_SERVED)]
    assert [
        record.getMessage()
        for record in caplog.records
        if "Route preference" in record.getMessage()
    ] == [f"Route preference of tenant {ALPHA} not served: {GHOST_NOT_SERVED}"]


async def test_a_routed_source_no_agent_searches_fails_naming_the_route(stack):
    dispatcher = _dispatcher(
        stack,
        _RecordingDispatcher,
        agents=("gateway_agent", "wiki_search_agent", "summarizer_agent"),
    )

    with pytest.raises(NoAgentServesRouteError) as raised:
        await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)

    assert (str(raised.value), raised.value.source, raised.value.form) == (
        "No registered agent serves raw_results for document: none declares the "
        "modality 'document' with the capability 'retrieval'",
        "document",
        "raw_results",
    )
    assert dispatcher.searches == []


async def test_a_summary_goes_to_the_agent_the_tenant_prefers_for_it(
    stack, registrations
):
    with registered_agent_service(_answering(BRIEF_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(
            _elsewhere(url, BRIEF, "summarization")
        )
        try:
            with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
                preferred = await dispatcher._execute_gateway_task(
                    SUMMARY_QUERY, {}, ALPHA
                )
                other = await dispatcher._route_agent(BETA, "document", "summary")
            built_in = await dispatcher._route_agent(ALPHA, "document", "summary")
        finally:
            await dispatcher.close_registered_agent_calls()

    assert (
        preferred["gateway"]["complexity"],
        preferred["gateway"]["generation_type"],
        preferred["gateway"]["routed_to"],
        preferred["downstream_result"],
    ) == ("simple", "summary", BRIEF, BRIEF_REPLY)
    assert [request["body"] for request in requests] == [
        {
            "agent_name": BRIEF,
            "query": SUMMARY_QUERY,
            "context": {
                "detected_modalities": ["document", "wiki"],
                "tenant_id": ALPHA,
                "top_k": 10,
                "modality": "document",
            },
        }
    ]
    assert dispatcher.searches == []
    assert (built_in, other) == ("summarizer_agent", "summarizer_agent")


async def test_a_report_is_written_by_the_agent_the_tenant_prefers_for_it(
    stack, registrations, ensure_served_llms
):
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    report = {
        **BRIEF_REPLY,
        "grounding": {"state": "threaded_results", "result_count": 2},
    }
    with registered_agent_service(_answering(report)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(
            _elsewhere(url, BRIEF, "detailed_report")
        )
        try:
            with _prefers(stack, ALPHA, {"document:detailed_report": BRIEF}):
                preferred = await dispatcher._execute_gateway_task(
                    REPORT_QUERY, {}, ALPHA
                )
                other = await dispatcher._route_agent(
                    BETA, "document", "detailed_report"
                )
            built_in = await dispatcher._route_agent(
                ALPHA, "document", "detailed_report"
            )
        finally:
            await dispatcher.close_registered_agent_calls()

    assert (
        preferred["gateway"]["generation_type"],
        preferred["gateway"]["routed_to"],
        preferred["downstream_result"],
        preferred["result"],
        preferred["message"],
    ) == (
        "detailed_report",
        "search_plan_agent",
        report,
        report["result"],
        report["message"],
    )
    [request] = requests
    assert (request["body"]["agent_name"], request["body"]["query"]) == (
        BRIEF,
        REPORT_QUERY,
    )
    assert request["body"]["context"]["search_results"] == preferred["results"]
    assert (built_in, other) == ("detailed_report_agent", "detailed_report_agent")


async def test_requests_in_flight_resolve_against_the_registry_as_it_changes(
    stack, registrations
):
    in_flight = 6
    arrived: list = []
    all_arrived, released = asyncio.Event(), asyncio.Event()

    class _GatedRoutes(AgentDispatcher):
        gated = False

        async def _route_agent(self, tenant_id, source, form):
            if self.gated:
                arrived.append(tenant_id)
                if len(arrived) == in_flight:
                    all_arrived.set()
                await asyncio.wait_for(released.wait(), timeout=60)
            return await super()._route_agent(tenant_id, source, form)

    async def routed(dispatcher) -> list:
        """Each of ``in_flight`` concurrent requests' agent and degradations."""

        async def one():
            with collecting_degradations() as collected:
                reply = await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
            return reply["gateway"]["routed_to"], list(collected)

        return await asyncio.gather(*(one() for _ in range(in_flight)))

    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(stack, _GatedRoutes, store=await registrations())
        registry = dispatcher._registry
        notes = _elsewhere(url, NOTES, "retrieval")
        await registry.add_registration(notes)
        try:
            with _prefers(stack, ALPHA, {DOCUMENT_SEARCH: NOTES}):
                await dispatcher._execute_gateway_task(DOC_QUERY, {}, ALPHA)
                served_first = len(requests)
                dispatcher.gated = True
                rounds = []
                for change in (
                    lambda: registry.remove_registration(NOTES),
                    lambda: registry.add_registration(notes),
                ):
                    arrived.clear()
                    all_arrived.clear()
                    released.clear()
                    running = asyncio.ensure_future(routed(dispatcher))
                    await asyncio.wait_for(all_arrived.wait(), timeout=60)
                    await change()
                    released.set()
                    rounds.append(await running)
                dispatcher.gated = False
                served_gated = len(requests)

                async def toggling():
                    for _ in range(4):
                        await registry.remove_registration(NOTES)
                        await registry.add_registration(notes)

                free, _ = await asyncio.gather(routed(dispatcher), toggling())
        finally:
            await dispatcher.close_registered_agent_calls()

    not_served = (
        f"{NOTES} does not serve document:raw_results; routed to document_agent"
    )
    assert (served_first, arrived) == (1, [ALPHA] * in_flight)
    assert rounds == [
        [("document_agent", [Degradation(ROUTE_AGENT_UNAVAILABLE, not_served)])]
        * in_flight,
        [(NOTES, [])] * in_flight,
    ]
    assert served_gated == 1 + in_flight
    fell_back = ("document_agent", [Degradation(ROUTE_AGENT_UNAVAILABLE, not_served)])
    assert [
        outcome for outcome in free if outcome not in ((NOTES, []), fell_back)
    ] == []
    assert len(requests) - served_gated == free.count((NOTES, []))
    assert len(free) == in_flight


async def test_a_config_store_outage_fails_the_route_and_names_the_read(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    assert await dispatcher._route_agent(ALPHA, "document", "raw_results") == (
        "document_agent"
    )
    dead_port = _free_port()
    dispatcher._config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://127.0.0.1", backend_port=dead_port)
    )

    with pytest.raises(ConfigStoreUnavailableError) as raised:
        await dispatcher._route_agent(ALPHA, "document", "raw_results")

    message = str(raised.value)
    assert message.startswith(
        "Failed to read Vespa config document after 5 attempts over "
    ), message
    assert (
        f"ConnectionError: HTTPConnectionPool(host='127.0.0.1', port={dead_port}): "
        "Max retries exceeded with url: /document/v1/config_version_counter/"
        "config_metadata/docid/wikibeside%3Aalpha%3Arouting%3Agateway_agent%3A"
        "routing_config "
    ) in message


@contextlib.asynccontextmanager
async def _runtime_http(dispatcher):
    """An HTTP client of the runtime's agents routes over ``dispatcher``."""
    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")
    held = agents_router._dispatcher
    agents_router._dispatcher = dispatcher
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime"
        ) as client:
            yield client
    finally:
        agents_router._dispatcher = held
        await dispatcher.close_registered_agent_calls()


async def _named(client: httpx.AsyncClient, **route) -> tuple:
    response = await client.get("/agents/route", params=route)
    return response.status_code, response.json()


async def test_the_route_lookup_names_the_agent_a_tenant_prefers_for_the_source(
    stack, registrations
):
    dispatcher = _dispatcher(stack, store=await registrations())
    await dispatcher._registry.add_registration(
        _elsewhere("http://127.0.0.1:9", BRIEF, "summarization")
    )
    async with _runtime_http(dispatcher) as client:
        with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
            preferred = await _named(
                client, tenant_id=ALPHA, form="summary", source="document"
            )
            other_source = await _named(
                client, tenant_id=ALPHA, form="summary", source="wiki"
            )
            other_form = await _named(
                client, tenant_id=ALPHA, form="detailed_report", source="document"
            )
            no_source = await _named(client, tenant_id=ALPHA, form="summary")
            other_tenant = await _named(
                client, tenant_id=BETA, form="summary", source="document"
            )
        built_in = await _named(
            client, tenant_id=ALPHA, form="summary", source="document"
        )

    assert preferred == (
        200,
        {"form": "summary", "source": "document", "agent": BRIEF},
    )
    assert other_source == (
        200,
        {"form": "summary", "source": "wiki", "agent": "summarizer_agent"},
    )
    assert other_form == (
        200,
        {
            "form": "detailed_report",
            "source": "document",
            "agent": "detailed_report_agent",
        },
    )
    assert no_source == (
        200,
        {"form": "summary", "source": None, "agent": "summarizer_agent"},
    )
    built_in_reply = (
        200,
        {"form": "summary", "source": "document", "agent": "summarizer_agent"},
    )
    assert (other_tenant, built_in) == (built_in_reply, built_in_reply)


async def test_the_route_lookup_refuses_what_is_no_route_and_names_what_none_serves(
    stack,
):
    dispatcher = _dispatcher(
        stack, agents=("gateway_agent", "document_agent", "wiki_search_agent")
    )
    async with _runtime_http(dispatcher) as client:
        of_source = await _named(
            client, tenant_id=ALPHA, form="summary", source="document"
        )
        of_form = await _named(client, tenant_id=ALPHA, form="detailed_report")
        searched = await _named(
            client, tenant_id=ALPHA, form="raw_results", source="document"
        )
        bad_source = await client.get(
            "/agents/route",
            params={"tenant_id": ALPHA, "form": "summary", "source": "slides"},
        )
        bad_form = await client.get(
            "/agents/route", params={"tenant_id": ALPHA, "form": "essay"}
        )
        no_tenant = await client.get("/agents/route", params={"form": "summary"})

    assert of_source == (
        404,
        {
            "detail": "No registered agent serves summary for document: none "
            "declares the modality 'document' with the capability 'summarization'"
        },
    )
    assert of_form == (
        404,
        {
            "detail": "No registered agent serves detailed_report: none declares "
            "the capability 'detailed_report'"
        },
    )
    assert searched == (
        200,
        {"form": "raw_results", "source": "document", "agent": "document_agent"},
    )
    assert [
        (response.status_code, [e["loc"] for e in response.json()["detail"]])
        for response in (bad_source, bad_form, no_tenant)
    ] == [
        (422, [["query", "source"]]),
        (422, [["query", "form"]]),
        (422, [["query", "tenant_id"]]),
    ]


async def test_a_config_store_outage_fails_the_route_lookup_as_unavailable(stack):
    dispatcher = _dispatcher(stack)
    dispatcher._config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://127.0.0.1", backend_port=_free_port()
        )
    )
    async with _runtime_http(dispatcher) as client:
        down = await _named(client, tenant_id=ALPHA, form="summary", source="document")

    assert down == (
        503,
        {
            "detail": {
                "error": "config_store_unavailable",
                "message": "The configuration store did not answer; retry.",
                "failure": "ConfigStoreUnavailableError",
                "tenant_id": ALPHA,
            }
        },
    )


async def test_concurrent_route_lookups_of_two_tenants_each_get_their_own_agent(
    stack, registrations
):
    dispatcher = _dispatcher(stack, store=await registrations())
    await dispatcher._registry.add_registration(
        _elsewhere("http://127.0.0.1:9", BRIEF, "summarization")
    )
    reading = threading.Barrier(8, timeout=30)
    read = dispatcher._read_tenant_routes

    def read_together(tenant_id):
        reading.wait()
        return read(tenant_id)

    dispatcher._read_tenant_routes = read_together
    async with _runtime_http(dispatcher) as client:
        with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
            named = await asyncio.gather(
                *(
                    _named(
                        client,
                        tenant_id=(ALPHA, BETA)[index % 2],
                        form="summary",
                        source="document",
                    )
                    for index in range(8)
                )
            )

    assert [reply["agent"] for _, reply in named] == [BRIEF, "summarizer_agent"] * 4


JOB_ACTION = "summarize it for the crew"


async def _job_steps(client, tenant_id: str, monkeypatch) -> job_executor.Step:
    """A job of ``tenant_id`` asking ``DOC_QUERY`` then ``JOB_ACTION``."""
    monkeypatch.setattr(job_executor, "_detect_deliveries", lambda *a: [])
    return await job_executor._run_steps(
        client, "http://runtime", tenant_id, "j1", DOC_QUERY, [JOB_ACTION], None
    )


async def test_a_jobs_summary_is_written_by_the_agent_the_tenant_prefers_for_its_source(
    stack, registrations, monkeypatch
):
    with registered_agent_service(_answering(BRIEF_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(
            _elsewhere(url, BRIEF, "summarization")
        )
        async with _runtime_http(dispatcher) as client:
            found = await job_executor._search(
                client, "http://runtime", ALPHA, DOC_QUERY
            )
            dispatcher.searches.clear()
            with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
                step = await _job_steps(client, ALPHA, monkeypatch)

    documents, pages = found.text.split("\n\nFrom the wiki:\n")
    assert documents == f"Found 2 documents for '{DOC_QUERY}'\n" + "\n".join(
        f"- {document['title']}: {document['title']}. {document['text']}"
        for document in ALPHA_DOCUMENTS
    )
    # The page that records the decision ranks first; the other two tie closely.
    decision, *others = (
        f"- Session — {asked}: {answered}" for asked, answered in ALPHA_PAGES
    )
    listed = pages.split("\n")
    assert (listed[0], sorted(listed[1:])) == (decision, sorted(others))
    assert found.source == "document"
    assert step == job_executor.Step(BRIEF_REPLY["result"]["result"], "document")
    (request,) = requests
    sent = dict(request["body"]["context"])
    assert re.fullmatch(r"[0-9a-f]{32}", sent.pop("request_id"))
    assert (
        request["path"],
        request["body"]["agent_name"],
        request["body"]["query"],
    ) == (
        "/tasks/send",
        BRIEF,
        JOB_ACTION,
    )
    assert sent == {
        "tenant_id": ALPHA,
        "search_results": [
            {
                "title": DOC_QUERY,
                "content_type": "text",
                "description": found.text,
                "score": 1.0,
            }
        ],
    }
    # The job's one search is its query's; the summary searches nothing.
    assert sorted(dispatcher.searches) == _built_in_search(ALPHA)


async def test_a_jobs_preferred_summary_agent_that_is_down_fails_the_job(
    stack, registrations, monkeypatch
):
    dispatcher = _dispatcher(stack, store=await registrations())
    await dispatcher._registry.add_registration(
        _elsewhere(f"http://127.0.0.1:{_free_port()}", BRIEF, "summarization")
    )
    async with _runtime_http(dispatcher) as client:
        with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
            with pytest.raises(httpx.HTTPStatusError) as raised:
                await _job_steps(client, ALPHA, monkeypatch)

    assert raised.value.response.status_code == 502
    assert str(raised.value.request.url) == (f"http://runtime/agents/{BRIEF}/process")
    assert raised.value.response.json()["detail"]["error"] == (
        "registered_agent_unavailable"
    )


# Telegram users, each registered with one tenant, and the chat each writes in.
ALPHA_USER, BETA_USER = 7, 8
ALPHA_CHAT, BETA_CHAT = 70, 80
USERS = {ALPHA_USER: ALPHA, BETA_USER: BETA}
ASKED_WITH_THE_FORM = [
    ROUTER_INSTRUCTION,
    STEPS_INSTRUCTION,
    WANTS_INSTRUCTION,
    FORM_INSTRUCTION,
]
ASKED_WITHOUT_THE_FORM = ASKED_WITH_THE_FORM[:-1]
ALPHA_WIKI_TEXT = (
    "From the wiki:\n"
    "1. Session — which snow footage did we pick for the safety reel (score)\n"
    "2. Session — how often are the hives inspected (score)\n"
    "3. Session — who signs off the harbour dredging budget (score)"
)


def _alpha_hits_text(query: str) -> str:
    return (
        f"Found 2 documents for '{query}'\n\n"
        "1. Safety Reel Shot List (score)\n"
        "2. Harbour Dredging Survey (score)\n\n"
        f"{ALPHA_WIKI_TEXT}"
    )


ALPHA_SEARCH_TEXT = _alpha_hits_text(DOC_QUERY)
BETA_SEARCH_TEXT = (
    f"Found 2 documents for '{DOC_QUERY}'\n\n"
    "1. Fundraiser Poster Brief (score)\n"
    "2. Tide Table Notes (score)\n\n"
    "From the wiki:\n"
    "1. Session — which photo did we choose for the fundraiser poster (score)\n"
    "2. Session — when is the tide table printed (score)"
)
NOTES_TEXT = f"Found 1 results\n\n1. Unknown (score)\n\n{ALPHA_WIKI_TEXT}"
BRIEF_TEXT = "Reel 12 was picked for its clear ridge line."
# A report's text, then the tenant's saved wiki pages it was written beside.
REPORT_TEXT = f"{BRIEF_TEXT}\n\nFrom the wiki:\n" + "\n".join(
    f"- Session — {ALPHA_PAGES[page][0]}: {ALPHA_PAGES[page][1]}" for page in (0, 1, 2)
)
RUNTIME_DOWN_TEXT = "Service temporarily unavailable — please try again shortly."


def _sent_elsewhere(tenant_id: str, chat_id: int, **fixed) -> dict:
    """The context an agent served elsewhere is sent for a command from
    ``chat_id``: the request's own, with what the command fixed, and the
    source it was routed for."""
    return {
        "tenant_id": tenant_id,
        "context_id": str(chat_id),
        **fixed,
        "request_id": str(chat_id),
        "conversation_history": [],
    }


@contextlib.asynccontextmanager
async def _telegram(dispatcher, conversation_ledger, users=USERS):
    """Telegram chats answered by the messaging gateway over ``dispatcher``.
    The runtime keeps no conversation store here, so no turn has a history."""
    dispatcher.set_conversation_ledger(conversation_ledger)
    dispatcher._conversation_store_factory = lambda tenant_id: None
    with bot_api() as api:
        async with telegram_runtime(api, dispatcher, users) as chats:
            try:
                yield chats
            finally:
                while dispatcher._background_tasks:
                    await asyncio.gather(
                        *list(dispatcher._background_tasks), return_exceptions=True
                    )
                await dispatcher.close_registered_agent_calls()


def _unscored(text: str) -> str:
    """``text`` with each hit's score replaced: an embedder's score is
    repeatable to three decimals and a chat shows two."""
    return re.sub(r"\((-?\d+\.\d\d)\)", "(score)", text)


def _asked_of_the_router(stack: Stack, since: int) -> list:
    """Each router request since ``since`` as (the text, the instruction of
    each question)."""
    return [
        (
            request["queries"],
            [question["instruction"] for question in request["questions"]],
        )
        for request in stack.router_requests[since:]
    ]


def _decided(reply: dict) -> tuple:
    gateway = reply["gateway"]
    return (
        gateway["modality"],
        gateway["generation_type"],
        gateway["routed_to"],
        gateway["router_decision"],
        gateway["form_decision"],
    )


async def test_slash_search_lists_what_the_agent_of_the_routed_source_finds(
    stack, registrations, conversation_ledger
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher, store=await registrations())
    asked = len(stack.router_requests)
    async with _telegram(dispatcher, conversation_ledger) as chats:
        await chats.receive(
            text_update(chats.bot, f"/search {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER)
        )
        searched = _asked_of_the_router(stack, asked)
        await chats.receive(
            text_update(chats.bot, DOC_QUERY, ALPHA_CHAT + 1, ALPHA_USER)
        )
        typed = _asked_of_the_router(stack, asked)[len(searched) :]

    [(status, reply), (_, plain)] = chats.replies
    assert status == 200
    # The command fixed the form, so only a typed message has the router
    # asked for it.
    assert searched == [([f"{ROUTER_QUERY_PREFIX}{DOC_QUERY}"], ASKED_WITHOUT_THE_FORM)]
    assert typed == [([f"{ROUTER_QUERY_PREFIX}{DOC_QUERY}"], ASKED_WITH_THE_FORM)]
    assert (_decided(reply), _decided(plain)) == (
        ("document", "raw_results", "document_agent", "bound", "fixed"),
        ("document", "raw_results", "document_agent", "bound", "neither"),
    )
    assert _doc_ids(reply["results"]) == ["alpha_shot_list", "alpha_dredging"]
    assert _wiki_ids(reply["wiki"]["results"])[0] == stack.pages[ALPHA][0]
    assert "written" not in reply
    assert sorted(dispatcher.searches) == sorted(_built_in_search(ALPHA) * 2)
    assert [_unscored(text) for text in chats.api.texts(ALPHA_CHAT)] == [
        ALPHA_SEARCH_TEXT
    ]


async def test_slash_search_of_a_question_lists_hits_and_writes_no_answer(
    stack, registrations, conversation_ledger
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher, store=await registrations())
    async with _telegram(dispatcher, conversation_ledger) as chats:
        await chats.receive(
            text_update(chats.bot, f"/search {ASKED_QUERY}", ALPHA_CHAT, ALPHA_USER)
        )

    [(_, reply)] = chats.replies
    assert (reply["gateway"]["wants_decision"], _decided(reply)) == (
        "answer",
        ("document", "raw_results", "document_agent", "bound", "fixed"),
    )
    assert "written" not in reply
    assert "plan" not in reply
    assert sorted(dispatcher.searches) == sorted(_built_in_search(ALPHA))
    assert [_unscored(text) for text in chats.api.texts(ALPHA_CHAT)] == [
        _alpha_hits_text(ASKED_QUERY)
    ]


@pytest.mark.parametrize("answer", [{}, {"answer": "never"}], ids=["auto", "never"])
async def test_a_source_a_request_fixes_is_searched_alone(stack, answer):
    """The router sends WIKI_QUERY to the wiki, and a routed document search
    has the wiki searched beside it; a request that fixes the documents is
    searched in them alone, and the router is not asked for the source."""
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    asked = len(stack.router_requests)

    reply = await dispatcher._execute_gateway_task(
        WIKI_QUERY, {"route": {"source": "document"}, **answer}, ALPHA
    )

    assert _asked_of_the_router(stack, asked) == [
        (
            [f"{ROUTER_QUERY_PREFIX}{WIKI_QUERY}"],
            [STEPS_INSTRUCTION, WANTS_INSTRUCTION, FORM_INSTRUCTION],
        )
    ]
    assert _decided(reply) == (
        "document",
        "raw_results",
        "document_agent",
        "fixed",
        "neither",
    )
    assert (reply["gateway"]["confidence"], set(reply) & {"wiki", "searched_with"}) == (
        1.0,
        set(),
    )
    assert dispatcher.searches == [(ALPHA, "document", "document_agent", 10)]
    assert sorted(_doc_ids(reply["results"])) == ["alpha_dredging", "alpha_shot_list"]


async def test_slash_search_goes_to_the_agent_a_tenant_prefers_for_the_source(
    stack, registrations, conversation_ledger
):
    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(_elsewhere(url, NOTES, "retrieval"))
        async with _telegram(dispatcher, conversation_ledger) as chats:
            with _prefers(stack, ALPHA, {DOCUMENT_SEARCH: NOTES}):
                await chats.receive(
                    text_update(
                        chats.bot, f"/search {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER
                    )
                )
                asked = list(dispatcher.searches)
                await chats.receive(
                    text_update(chats.bot, f"/search {DOC_QUERY}", BETA_CHAT, BETA_USER)
                )

    [(_, preferred), (_, other)] = chats.replies
    assert _decided(preferred) == ("document", "raw_results", NOTES, "bound", "fixed")
    assert preferred["downstream_result"] == NOTES_REPLY
    assert [request["body"] for request in requests] == [
        {
            "agent_name": NOTES,
            "query": DOC_QUERY,
            "context": {
                **_sent_elsewhere(
                    ALPHA, ALPHA_CHAT, answer="never", route={"form": "raw_results"}
                ),
                "detected_modalities": ["document"],
                "top_k": 10,
                "modality": "document",
            },
        }
    ]
    # The built-in document search did not run for the tenant that prefers
    # the registered agent.
    assert asked == [(ALPHA, "wiki", "wiki_search_agent", 3)]
    assert [_unscored(text) for text in chats.api.texts(ALPHA_CHAT)] == [NOTES_TEXT]
    assert _decided(other) == (
        "document",
        "raw_results",
        "document_agent",
        "bound",
        "fixed",
    )
    assert sorted(_doc_ids(other["results"])) == [
        "beta_poster_brief",
        "beta_tide_table",
    ]
    assert [_unscored(text) for text in chats.api.texts(BETA_CHAT)] == [
        BETA_SEARCH_TEXT
    ]


async def test_slash_summarize_is_written_by_the_agent_the_routes_name(
    stack, registrations, conversation_ledger, ensure_served_llms
):
    from cogniverse_runtime.main import preload_served_context_windows
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    preload_served_context_windows(
        get_config(
            tenant_id=BETA, config_manager=stack.config_manager
        ).get_llm_config(),
        stack.config_manager.get_system_config().inference_service_urls,
    )
    asked = len(stack.router_requests)
    with registered_agent_service(_answering(BRIEF_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(
            _elsewhere(url, BRIEF, "summarization")
        )
        async with _telegram(dispatcher, conversation_ledger) as chats:
            with _prefers(stack, ALPHA, {"document:summary": BRIEF}):
                # The router reads no summary in DOC_QUERY: the command asks.
                await chats.receive(
                    text_update(
                        chats.bot, f"/summarize {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER
                    )
                )
                searched = list(dispatcher.searches)
                await chats.receive(
                    text_update(
                        chats.bot, f"/summarize {DOC_QUERY}", BETA_CHAT, BETA_USER
                    )
                )

    [(_, preferred), (_, other)] = chats.replies
    assert (
        _asked_of_the_router(stack, asked)
        == [([f"{ROUTER_QUERY_PREFIX}{DOC_QUERY}"], ASKED_WITHOUT_THE_FORM)] * 2
    )
    assert (preferred["gateway"]["complexity"], _decided(preferred)) == (
        "simple",
        ("document", "summary", BRIEF, "bound", "fixed"),
    )
    assert preferred["downstream_result"] == BRIEF_REPLY
    assert [request["body"] for request in requests] == [
        {
            "agent_name": BRIEF,
            "query": DOC_QUERY,
            "context": {
                **_sent_elsewhere(ALPHA, ALPHA_CHAT, route={"form": "summary"}),
                "detected_modalities": ["document", "wiki"],
                "top_k": 10,
                "modality": "document",
            },
        }
    ]
    assert searched == []
    assert chats.api.texts(ALPHA_CHAT) == [BRIEF_TEXT]
    assert (other["gateway"]["complexity"], _decided(other)) == (
        "simple",
        ("document", "summary", "summarizer_agent", "bound", "fixed"),
    )
    grounding = other["grounding"]
    assert (
        grounding["modalities"],
        grounding["profiles"],
        grounding["result_count"],
    ) == (
        ["document", "wiki"],
        [DOCUMENT_PROFILE, WIKI_PROFILE],
        len(BETA_DOCUMENTS) + len(BETA_PAGES) + len(BETA_FILED) + 1,
    )
    assert chats.api.texts(BETA_CHAT) == [other["answer"]]
    assert other["answer"] == extract_answer_text(other["downstream_result"])


async def test_slash_report_is_written_by_the_agent_a_tenant_prefers_for_it(
    stack, registrations, conversation_ledger, ensure_served_llms
):
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    report = {
        **BRIEF_REPLY,
        "grounding": {"state": "threaded_results", "result_count": 2},
    }
    asked = len(stack.router_requests)
    with registered_agent_service(_answering(report)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(
            _elsewhere(url, BRIEF, "detailed_report")
        )
        async with _telegram(dispatcher, conversation_ledger) as chats:
            with _prefers(stack, ALPHA, {"document:detailed_report": BRIEF}):
                # The router reads no report in DOC_QUERY: the command asks.
                await chats.receive(
                    text_update(
                        chats.bot, f"/report {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER
                    )
                )

    [(status, preferred)] = chats.replies
    assert _asked_of_the_router(stack, asked)[0] == (
        [f"{ROUTER_QUERY_PREFIX}{DOC_QUERY}"],
        ASKED_WITHOUT_THE_FORM,
    )
    gateway = preferred["gateway"]
    assert (
        gateway["complexity"],
        gateway["modality"],
        gateway["generation_type"],
        gateway["router_decision"],
        gateway["form_decision"],
    ) == ("complex", "document", "detailed_report", "bound", "fixed")
    assert (preferred["downstream_result"], preferred["result"]) == (
        report,
        report["result"],
    )
    [request] = requests
    assert (request["body"]["agent_name"], request["body"]["query"]) == (
        BRIEF,
        DOC_QUERY,
    )
    sent = request["body"]["context"]
    assert sent.pop("search_results") == preferred["results"]
    assert sent == {
        **_sent_elsewhere(ALPHA, ALPHA_CHAT, route={"form": "detailed_report"}),
        "detected_modalities": ["document"],
    }
    assert chats.api.texts(ALPHA_CHAT) == [REPORT_TEXT]


async def test_a_command_whose_preferred_agent_is_down_tells_the_chat(
    stack, registrations, conversation_ledger
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher, store=await registrations())
    address = f"127.0.0.1:{_free_port()}"
    down = f"http://{address}"
    await dispatcher._registry.add_registration(_elsewhere(down, NOTES, "retrieval"))
    async with _telegram(dispatcher, conversation_ledger) as chats:
        with _prefers(stack, ALPHA, {DOCUMENT_SEARCH: NOTES}):
            await chats.receive(
                text_update(chats.bot, f"/search {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER)
            )
            await chats.receive(
                text_update(chats.bot, f"/search {DOC_QUERY}", BETA_CHAT, BETA_USER)
            )

    [failed, (_, other)] = chats.replies
    assert failed == (
        502,
        {
            "detail": {
                "error": "registered_agent_unavailable",
                "message": f"Agent 'gateway_agent', served at {address}, gave "
                "no usable reply (unreachable).",
                "failure": "RegisteredAgentCallError",
                "agent": "gateway_agent",
                "address": address,
                "kind": "unreachable",
                "request_id": str(ALPHA_CHAT),
            }
        },
    )
    assert chats.api.texts(ALPHA_CHAT) == ["Error: Agent returned 502"]
    assert _decided(other)[2] == "document_agent"
    assert [_unscored(text) for text in chats.api.texts(BETA_CHAT)] == [
        BETA_SEARCH_TEXT
    ]


async def test_a_command_sent_while_the_runtime_is_down_tells_the_chat(
    stack, registrations, conversation_ledger
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher, store=await registrations())
    async with _telegram(dispatcher, conversation_ledger) as chats:
        await chats.receive(
            text_update(chats.bot, f"/search {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER)
        )
        up = chats.gateway.runtime_client._client
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{_free_port()}"
        ) as nothing_listens:
            chats.gateway.runtime_client._client = nothing_listens
            for command in ("/search", "/summarize", "/report"):
                await chats.receive(
                    text_update(
                        chats.bot, f"{command} {DOC_QUERY}", ALPHA_CHAT, ALPHA_USER
                    )
                )
        chats.gateway.runtime_client._client = up

    assert len(chats.replies) == 1
    assert [_unscored(text) for text in chats.api.texts(ALPHA_CHAT)] == [
        ALPHA_SEARCH_TEXT,
        RUNTIME_DOWN_TEXT,
        RUNTIME_DOWN_TEXT,
        RUNTIME_DOWN_TEXT,
    ]


async def test_concurrent_commands_of_two_tenants_each_get_their_own_route(
    stack, registrations, conversation_ledger
):
    each = 5
    users = {
        **{700 + n: ALPHA for n in range(each)},
        **{800 + n: BETA for n in range(each)},
    }
    with registered_agent_service(_answering(NOTES_REPLY)) as (url, requests):
        dispatcher = _dispatcher(
            stack, _RecordingDispatcher, store=await registrations()
        )
        await dispatcher._registry.add_registration(_elsewhere(url, NOTES, "retrieval"))
        async with _telegram(dispatcher, conversation_ledger, users) as chats:
            with _prefers(stack, ALPHA, {DOCUMENT_SEARCH: NOTES}):
                await asyncio.gather(
                    *(
                        chats.receive(
                            text_update(chats.bot, f"/search {DOC_QUERY}", user, user)
                        )
                        for user in users
                    )
                )

    assert {
        user: [_unscored(text) for text in chats.api.texts(user)] for user in users
    } == {
        user: [NOTES_TEXT if tenant == ALPHA else BETA_SEARCH_TEXT]
        for user, tenant in users.items()
    }
    assert sorted(
        (
            request["body"]["context"]["tenant_id"],
            request["body"]["context"]["context_id"],
        )
        for request in requests
    ) == [(ALPHA, str(700 + n)) for n in range(each)]
    assert sorted(dispatcher.searches) == sorted(
        [(ALPHA, "wiki", "wiki_search_agent", 3)] * each
        + [
            (BETA, "document", "document_agent", 10),
            (BETA, "wiki", "wiki_search_agent", 3),
        ]
        * each
    )
