"""A query the gateway routes to a tenant's notes or its code searches both.

A test-owned Vespa holds the tenants' config, schema registry and adapter
registry, the notes fed through each tenant's ingestion backend with the
served text embedder, the code chunks the code ingestion path cut and fed
with it, and the wiki pages the production WikiManager wrote with it too. The router and GLiNER
answer from recordings through the production clients over HTTP.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID, canonical_tenant_id
from cogniverse_core.query.encoders import EncoderUnavailableError
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_foundation.dspy import LenientJSONAdapter
from cogniverse_foundation.telemetry.request_degradation import (
    collecting_degradations,
)
from cogniverse_runtime.a2a_executor import stream_agent_events
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import (
    CITABLE_WIKI_FILTERS,
    AgentDispatcher,
    _flatten_search_hit,
    document_search_target,
)
from cogniverse_runtime.reply_progress import REPLY_PHASES
from cogniverse_vespa.config.config_store import VespaConfigStore
from cogniverse_vespa.search_backend import EMBEDDING_CLOSENESS_FEATURE
from tests.runtime.integration.test_wiki_beside_routed_search import (
    DOCUMENT_REPLY_KEYS,
    SCORE_REPEATABILITY,
    SUMMARY_REPLY_KEYS,
    WIKI_REPLY_KEYS,
    _adapter,
    _encoder_service,
    _free_port,
    _grounding_budget,
    _inference_at,
    _RecordingDispatcher,
    _served,
    _wait_for_documents,
)
from tests.utils.recorded_endpoints import (
    RECORDED_REFUSAL,
    recorded_completion_lm,
    recorded_gliclass_router,
    recorded_gliner_client,
)
from tests.utils.shipped_agents import SHIPPED_WRITER, shipped_endpoint
from tests.utils.vespa_docker import VespaDockerManager
from tests.utils.vespa_test_helpers import feed_text_documents

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = _REPO_ROOT / "configs" / "schemas"
_SHIPPED = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_PROFILES = _SHIPPED["backend"]["profiles"]
CODE_PROFILE = _SHIPPED["backend"]["default_profiles"]["code"]["profile"]
# The shipped notes and code profiles share the text embedder. Code reaches it
# here under a name of its own, so a test can fail one leg and not the other.
CODE_SERVICE = "code_text_embedder"
_PROFILES[CODE_PROFILE]["inference_services"]["embedding"] = CODE_SERVICE

NOTES_PROFILE = document_search_target(_SHIPPED["backend"], lambda schema: False)[
    "text_profile"
]
WIKI_PROFILE = _SHIPPED["backend"]["default_profiles"]["wiki"]["profile"]
NOTES_SCHEMA = _PROFILES[NOTES_PROFILE]["schema_name"]
CODE_SCHEMA = _PROFILES[CODE_PROFILE]["schema_name"]
WIKI_SCHEMA = _PROFILES[WIKI_PROFILE]["schema_name"]
NOTES_SERVICE = _PROFILES[NOTES_PROFILE]["inference_services"]["embedding"]
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _PROFILES.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}

BOTH = "notescode:both"
ALL = "notescode:all"
CODE_ONLY = "notescode:code"
NOTES_ONLY = "notescode:notes"

NOTES_QUERY = "what port does the web client's server listen on"
CODE_QUERY = "how much heap does the vespa config server get"
ALL_NOTES_QUERY = "how often does the harbour tide gauge poll its sensor"
SUMMARY_QUERY = "give me the gist of how often the tide gauge polls the harbour"
BOUND_NOTES_QUERY = "which port is the web client's server bound to"
BOUND_CODE_QUERY = "function that builds the vespa config server heap flags"
ANSWERS = {
    f"{ROUTER_QUERY_PREFIX}{NOTES_QUERY}": {"document": 0.60, "code": 0.40},
    f"{ROUTER_QUERY_PREFIX}{CODE_QUERY}": {"document": 0.38, "code": 0.62},
    f"{ROUTER_QUERY_PREFIX}{BOUND_NOTES_QUERY}": {"document": 0.95, "code": 0.05},
    f"{ROUTER_QUERY_PREFIX}{BOUND_CODE_QUERY}": {"document": 0.05, "code": 0.95},
    f"{ROUTER_QUERY_PREFIX}{ALL_NOTES_QUERY}": {
        "document": 0.55,
        "wiki": 0.30,
        "code": 0.15,
    },
    f"{ROUTER_QUERY_PREFIX}{SUMMARY_QUERY}": {
        "document": 0.35,
        "code": 0.58,
        "wiki": 0.07,
    },
}
# Queries the router binds to the notes and judges to need several steps.
PORT_COMPARISON = "compare the port in the web client notes with what the code binds"
HEAP_COMPARISON = "compare the heap in the sizing notes with what the code sets"
TIDE_COMPARISON = "compare the tide gauge notes with what the code polls"
SEVERAL = {
    f"{ROUTER_QUERY_PREFIX}{PORT_COMPARISON}": 0.9,
    f"{ROUTER_QUERY_PREFIX}{HEAP_COMPARISON}": 0.9,
    f"{ROUTER_QUERY_PREFIX}{TIDE_COMPARISON}": 0.9,
}
ANSWERS.update(
    {text: {"document": 0.95, "code": 0.05, "wiki": 0.0} for text in SEVERAL}
)
# Queries the router binds to the notes and judges one search that asks a
# question.
PORT_QUESTION = "which port does the web client's server listen on by default"
TIDE_QUESTION = "how often is the harbour tide gauge serviced"
WANTS = {
    f"{ROUTER_QUERY_PREFIX}{PORT_QUESTION}": 0.9,
    f"{ROUTER_QUERY_PREFIX}{TIDE_QUESTION}": 0.9,
}
ANSWERS.update({text: {"document": 0.95, "code": 0.05, "wiki": 0.0} for text in WANTS})
# A question the router binds to the code, which is searched with the notes
# beside it.
START_QUESTION = "which function starts the web client's server"
WANTS[f"{ROUTER_QUERY_PREFIX}{START_QUESTION}"] = 0.9
ANSWERS[f"{ROUTER_QUERY_PREFIX}{START_QUESTION}"] = {"code": 0.96, "document": 0.04}
FORM = {f"{ROUTER_QUERY_PREFIX}{SUMMARY_QUERY}": {"summary": 0.82}}

BOTH_NOTES = (
    {
        "id": "both_port_notes",
        "title": "Web Client Notes",
        "text": (
            "The web client's server listens on port 8090 behind the ingress, "
            "and its dev server proxies API calls to the runtime."
        ),
    },
    {
        "id": "both_heap_notes",
        "title": "Vespa Sizing Notes",
        "text": (
            "The Vespa config server is given a two gigabyte heap, and the "
            "content nodes keep the rest of the pod memory for attributes."
        ),
    },
)
# One function per file, so each file is one code chunk.
BOTH_CODE = {
    "web_server.py": (
        'def serve_web_client(host="0.0.0.0", port=8090):\n'
        '    """Start the web client\'s server, listening on port 8090."""\n'
        "    return start_server(host, port)\n"
    ),
    "vespa_sizing.py": (
        "def config_server_jvm_args(heap_mb=2048):\n"
        '    """JVM flags that give the Vespa config server a 2 GB heap."""\n'
        '    return [f"-Xmx{heap_mb}m", f"-Xms{heap_mb}m"]\n'
    ),
}
ALL_NOTES = (
    {
        "id": "all_tide_notes",
        "title": "Harbour Office Notes",
        "text": (
            "The tide gauge service polls the harbour sensor every ninety "
            "seconds and keeps a week of readings."
        ),
    },
)
ALL_CODE = {
    "tide_gauge.py": (
        "def poll_tide_gauge(sensor, interval_s=90):\n"
        '    """Poll the harbour tide sensor every ninety seconds."""\n'
        "    return sensor.read(interval_s)\n"
    ),
    "crane_schedule.py": (
        "def crane_bookings(schedule, day):\n"
        '    """Container unloading slots booked for crane two on that day."""\n'
        "    return [slot for slot in schedule if slot.day == day]\n"
    ),
}
ALL_PAGES = (
    (
        "how often does the tide gauge poll",
        "The tide gauge polls the harbour sensor every ninety seconds.",
    ),
    (
        "when is crane two booked",
        "Crane two is booked on Tuesday mornings for container unloading.",
    ),
)

# The code ids the code ingestion path gives each corpus chunk.
WEB_SERVER = "web_server_serve_web_client_1"
VESPA_SIZING = "vespa_sizing_config_server_jvm_args_1"
TIDE_GAUGE = "tide_gauge_poll_tide_gauge_1"
CRANE_SCHEDULE = "crane_schedule_crane_bookings_1"

# Keys a reply whose hits merge the routed search and the search beside it
# carries: the routed search's reply keys and the other search's reply.
NOTES_MERGED_KEYS = DOCUMENT_REPLY_KEYS | {"searched_with"}
CODE_MERGED_KEYS = WIKI_REPLY_KEYS | {"searched_with"}


@dataclasses.dataclass
class Stack:
    http_port: int
    config_manager: ConfigManager
    schema_loader: FilesystemSchemaLoader
    adapters: object
    pages: dict
    wiki_managers: object


def _notes_ids(hits) -> list:
    return [hit["document_id"] for hit in hits]


def _code_ids(hits) -> list:
    return [hit["metadata"]["code_id"] for hit in hits]


_IDS_OF_SOURCE = {"document": _notes_ids, "code": _code_ids}


def _tagged_ids(hits) -> list:
    """Each merged hit as (its source tag, its id within that source)."""
    return [(hit["source"], _IDS_OF_SOURCE[hit["source"]]([hit])[0]) for hit in hits]


def _tagged(hit: dict, source: str, reply: dict) -> dict:
    """``hit`` as a merged reply carries it: tagged with the source it came
    from and the span of the search that returned it."""
    return {**hit, "source": source, "span_id": reply["span_id"]}


def _today(reply_alone: dict) -> dict:
    """The gateway's reply for a search routed alone, without its triage."""
    return {**reply_alone, "agent": "gateway_agent", "downstream_result": reply_alone}


def _without_gateway(reply: dict) -> dict:
    return {key: value for key, value in reply.items() if key != "gateway"}


def _own_searches_hits(reply: dict) -> list:
    """The reply's hits as its own searches returned them, in the reply's
    order: the routed search's when no search beside it ran, else each
    looked up by source and id in the search that returned it and tagged as
    a merged reply carries it."""
    ran = [s for s in reply.get("searched_with", []) if "degraded" not in s]
    if not ran:
        return reply["downstream_result"]["results"]
    searches = {
        reply["gateway"]["modality"]: reply["downstream_result"],
        **{search["source"]: search for search in ran},
    }
    own = {
        (source, _IDS_OF_SOURCE[source]([hit])[0]): _tagged(hit, source, search)
        for source, search in searches.items()
        for hit in search["results"]
    }
    return [own[key] for key in _tagged_ids(reply["results"])]


def _beside_warnings(caplog, source: str) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.agent_dispatcher"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith(f"{source.capitalize()} search")
    ]


@pytest.fixture(scope="module")
def services():
    with (
        recorded_gliclass_router(ANSWERS, several=SEVERAL, wants=WANTS, form=FORM) as (
            router,
            _,
        ),
        recorded_gliner_client(
            [], model_name=RoutingConfigUnified(tenant_id=BOTH).gliner_model
        ) as gliner,
    ):
        yield {"router_url": router._url, "gliner_url": gliner._url}


@pytest.fixture(scope="module")
def notes_code_vespa():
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
    info = manager.start_container(f"notes-code-{uuid.uuid4().hex}")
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


def _feed_code(stack_parts: dict, backend, tenant_id: str, files: dict) -> None:
    """``files`` cut into chunks by the code profile's own segmentation and fed
    through the tenant's ingestion backend."""
    from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
        EmbeddingGeneratorImpl,
    )
    from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory

    corpus_dir = stack_parts["tmp"].mktemp(f"code_{uuid.uuid4().hex[:6]}")
    for name, source in files.items():
        (corpus_dir / name).write_text(source)
    profile = _PROFILES[CODE_PROFILE]
    strategy_set = StrategyFactory.create_from_profile_config(profile)
    segmentation = asyncio.run(
        strategy_set._process_segmentation(
            strategy_set.segmentation,
            corpus_dir,
            None,
            SimpleNamespace(logger=logger),
        )
    )
    code_files = segmentation["code_files"]
    generator = EmbeddingGeneratorImpl(
        dict(profile, remote_inference_url=stack_parts["text_embedder_url"]),
        logger,
        backend,
    )
    result = generator.generate_embeddings(
        {"video_id": corpus_dir.name, "code_files": code_files},
        stack_parts["tmp"].mktemp("code_out"),
    )
    assert (
        result.total_documents,
        result.documents_processed,
        result.documents_fed,
        result.errors,
    ) == (len(files), len(files), len(files), [])


def _seed_tenant(
    stack_parts: dict, tenant_id: str, notes: tuple, code: dict, pages: tuple
) -> list:
    """The tenant's profiles, its deployed schemas, its notes and its code fed
    through its ingestion backend, and its wiki sessions filed by the
    production WikiManager. Returns the filed pages' ids, in filing order."""
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (
        BackendFactory,
    )

    config_manager = stack_parts["config_manager"]
    names = (
        ([NOTES_PROFILE] if notes else [])
        + ([CODE_PROFILE] if code else [])
        + ([WIKI_PROFILE] if pages else [])
    )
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
    if notes:
        fed = feed_text_documents(
            backend_client=backend,
            schema_name=NOTES_SCHEMA,
            inference_url=stack_parts["text_embedder_url"],
            documents=notes,
            corpus_id=f"{safe}_notes",
        )
        assert (fed.documents_fed, fed.documents_processed, fed.errors) == (
            len(notes),
            len(notes),
            [],
        )
    if code:
        _feed_code(stack_parts, backend, tenant_id, code)
    page_ids = []
    if pages:
        wiki = stack_parts["wiki_managers"](tenant_id)
        page_ids = [
            wiki.file_answer(
                query=query,
                answer=response,
                sources=[],
                agent_name="summarizer_agent",
            ).doc_id
            for query, response in pages
        ]
    http_port = stack_parts["http_port"]
    if notes:
        _wait_for_documents(http_port, f"{NOTES_SCHEMA}_{safe}", len(notes))
    if code:
        _wait_for_documents(http_port, f"{CODE_SCHEMA}_{safe}", len(code))
    if pages:
        # The sessions and the index page the last filing rebuilt.
        _wait_for_documents(http_port, f"{WIKI_SCHEMA}_{safe}", len(pages) + 1)
    return page_ids


@pytest.fixture(scope="module")
def stack(
    notes_code_vespa,
    services,
    text_embedder_url,
    served_semantic_embedder,
    tmp_path_factory,
):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_runtime.main import build_wiki_manager_factory
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    http_port = notes_code_vespa["http_port"]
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
                NOTES_SERVICE: text_embedder_url,
                CODE_SERVICE: text_embedder_url,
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
        "text_embedder_url": text_embedder_url,
        "tmp": tmp_path_factory,
        "wiki_managers": build_wiki_manager_factory(
            resolve_wiki_backend,
            get_config(SYSTEM_TENANT_ID, config_manager),
            config_manager,
        ),
    }
    try:
        pages = {
            tenant_id: _seed_tenant(stack_parts, tenant_id, notes, code, tenant_pages)
            for tenant_id, notes, code, tenant_pages in (
                (BOTH, BOTH_NOTES, BOTH_CODE, ()),
                (ALL, ALL_NOTES, ALL_CODE, ALL_PAGES),
                (CODE_ONLY, (), BOTH_CODE, ()),
                (NOTES_ONLY, BOTH_NOTES, {}, ()),
            )
        }
        for tenant_id in (BOTH, ALL):
            _adapter(adapters, tenant_id)
        yield Stack(
            http_port=http_port,
            config_manager=config_manager,
            schema_loader=schema_loader,
            adapters=adapters,
            pages=pages,
            wiki_managers=stack_parts["wiki_managers"],
        )
    finally:
        tenant_manager.set_config_manager(previous[0])
        tenant_manager.set_schema_loader(previous[1])
        BackendRegistry.clear_instances()


def _dispatcher(stack: Stack, dispatcher_cls=AgentDispatcher) -> AgentDispatcher:
    """A dispatcher serving the shipped document, code, wiki and summarizer
    agents."""
    from cogniverse_agents.adapter_loader import ActiveAdapterResolver

    registry = AgentRegistry(tenant_id=BOTH, config_manager=stack.config_manager)
    for name in (
        "gateway_agent",
        "search_plan_agent",
        "cited_answer_agent",
        "document_agent",
        "code_search_agent",
        "wiki_search_agent",
        "summarizer_agent",
    ):
        entry = _SHIPPED["agents"][name]
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url=entry["url"],
                capabilities=list(entry["capabilities"]),
                modalities=list(entry.get("modalities", [])),
                streams_answer_tokens=entry.get("streams_answer_tokens", False),
            )
        )
    dispatcher = dispatcher_cls(
        agent_registry=registry,
        config_manager=stack.config_manager,
        schema_loader=stack.schema_loader,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: stack.adapters, ttl_s=0.0
    )
    return dispatcher


async def _notes_alone(dispatcher, query: str, tenant_id: str, top_k: int = 10):
    return await dispatcher._execute_document_search_task(query, tenant_id, top_k)


async def _code_alone(dispatcher, query: str, tenant_id: str, top_k: int = 10):
    return await dispatcher._execute_search_task(
        query, tenant_id, top_k, modality="code", agent_name="code_search_agent"
    )


async def test_every_text_search_reports_how_similar_its_hits_are(stack):
    """The closeness of each hit's vector to the query's, whatever the
    ranking adds to it, from the model every text collection is embedded
    with."""
    dispatcher = _dispatcher(stack)
    notes = await _notes_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    code = await _code_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    wiki = await dispatcher._execute_search_task(
        ALL_NOTES_QUERY, ALL, 2, modality="wiki", agent_name="wiki_search_agent"
    )

    [model] = {
        _PROFILES[profile]["embedding_model"]
        for profile in (NOTES_PROFILE, CODE_PROFILE, WIKI_PROFILE)
    }
    reported = [
        (source, hit["similarity"]["model"], hit["similarity"]["value"])
        for source, reply in (("document", notes), ("code", code), ("wiki", wiki))
        for hit in reply["results"]
    ]
    assert [(source, of) for source, of, _ in reported] == [
        ("document", model),
        ("code", model),
        ("code", model),
        ("wiki", model),
        ("wiki", model),
    ]
    assert [
        sorted(hit["similarity"].items())
        for reply in (notes, code, wiki)
        for hit in reply["results"]
    ] == [
        [("measure", EMBEDDING_CLOSENESS_FEATURE), ("model", model), ("value", value)]
        for _, _, value in reported
    ]
    assert [value for _, _, value in reported] == pytest.approx(
        [0.6465, 0.6497, 0.5196, 0.6627, 0.5334], abs=SCORE_REPEATABILITY
    )
    # The notes are ranked by their text too, so their score is not it.
    assert notes["results"][0]["relevance_score"] == pytest.approx(
        0.6864, abs=SCORE_REPEATABILITY
    )
    assert [
        sorted(key for key in hit["metadata"] if key.endswith("features"))
        for hit in code["results"]
    ] == [[], []]


async def test_a_report_and_a_summary_rate_hits_by_the_similarity_they_all_report(
    stack, tmp_path, monkeypatch
):
    """Notes, code and wiki pages are measured alike, so a report and a
    summary of them say how relevant they are. With one hit found by its page
    alone, which reports no similarity, they say so of none. Each hit is of
    the kind its own search finds, in the order given."""
    dispatcher = _dispatcher(stack)
    notes = await _notes_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    code = await _code_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    wiki = await dispatcher._execute_search_task(
        ALL_NOTES_QUERY, ALL, 2, modality="wiki", agent_name="wiki_search_agent"
    )
    hits = [*notes["results"], *code["results"], *wiki["results"]]
    unmeasured = [{**hits[0], "similarity": None}, *hits[1:]]
    values = [hit["similarity"]["value"] for hit in hits]
    requests: list = []
    reports = []
    summaries = []
    written = json.dumps(
        {
            "reasoning": "The notes say it.",
            "summary": "The gauge polls every minute.",
            "key_points": "The notes name the gauge.",
            "confidence_score": "0.9",
            "executive_summary": "The gauge polls every minute.",
            "key_findings": ["The notes name the gauge."],
            "recommendations": ["Read the notes."],
        }
    )
    with recorded_completion_lm(written, requests, context_window=8192) as lm:
        primary = {
            "model": lm.model,
            "api_base": lm.kwargs["api_base"],
            "api_key": "not-required",
            "max_tokens": 256,
            "num_retries": 0,
        }
        config = tmp_path / "config.json"
        config.write_text(json.dumps({**_SHIPPED, "llm_config": {"primary": primary}}))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config))
        for found in (hits, unmeasured):
            reply = await dispatcher._execute_detailed_report_task(
                ALL_NOTES_QUERY, ALL, {"search_results": found}
            )
            reports.append(reply["result"])
        # The runtime's own adapter: DSPy's default asks again when a reply is
        # JSON.
        with dspy.context(adapter=LenientJSONAdapter()):
            for found in (hits, unmeasured):
                reply = await dispatcher._execute_summarization_task(
                    ALL_NOTES_QUERY, ALL, {"search_results": found}
                )
                summaries.append(reply["result"])

    def stated(request: dict) -> list:
        """What each hit's line says after its title."""
        return re.findall(
            r"^- .* \((\w+(?:, [^()]*)?)\): ",
            request["messages"][1]["content"],
            re.MULTILINE,
        )

    kinds = ["document", "code", "code", "wiki", "wiki"]
    rated = [f"{kind}, relevance: {value:.2f}" for kind, value in zip(kinds, values)]
    assert [stated(request) for request in requests] == [rated, kinds, rated, kinds]
    average = sum(values) / 5
    assert [
        report["thinking_process"]["content_analysis"]["content_types"]
        for report in reports
    ] == [{"document": 1, "code": 2, "wiki": 2}] * 2
    # Five results and three themes: 0.9 and 0.8 beside the average relevance.
    assert [summary["confidence_score"] for summary in summaries] == [
        pytest.approx((0.9 + average + 0.8) / 3),
        None,
    ]
    assert [
        list(summary["thinking_phase"]["relevance_scores"].values())
        for summary in summaries
    ] == [values, []]
    rest = {"completeness": 0.25, "visual_analysis": 0.3, "technical_analysis": 0.6}
    assert [report["confidence_assessment"] for report in reports] == [
        {
            # A quarter of 20 results, no picture, and one technical aspect.
            "overall": pytest.approx(average * 0.4 + 0.05 + 0.06 + 0.12),
            "data_quality": pytest.approx(average),
            **rest,
        },
        rest,
    ]
    assert [
        sorted(report["thinking_process"]["content_analysis"]) for report in reports
    ] == [
        [
            "avg_relevance",
            "content_types",
            "duration_distribution",
            "quality_metrics",
            "total_results",
        ],
        ["content_types", "duration_distribution", "total_results"],
    ]


async def test_a_notes_query_merges_the_notes_and_the_code_most_similar_first(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, NOTES_QUERY, BOTH)
    code = await _code_alone(dispatcher, NOTES_QUERY, BOTH)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(NOTES_QUERY, {}, BOTH)

    port, heap = notes["results"]
    web, sizing = code["results"]
    assert (_notes_ids(notes["results"]), _code_ids(code["results"])) == (
        ["both_port_notes", "both_heap_notes"],
        [WEB_SERVER, VESPA_SIZING],
    )
    assert set(reply) == NOTES_MERGED_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "top2",
        "document_agent",
    )
    assert _without_gateway(reply) == _served(
        {
            **_today(notes),
            "message": f"Found 4 results for '{NOTES_QUERY}'",
            "results_count": 4,
            "results": [
                _tagged(port, "document", notes),
                _tagged(web, "code", code),
                _tagged(heap, "document", notes),
                _tagged(sizing, "code", code),
            ],
            "searched_with": [{"source": "code", **code}],
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert _tagged_ids(reply["results"]) == [
        ("document", "both_port_notes"),
        ("code", WEB_SERVER),
        ("document", "both_heap_notes"),
        ("code", VESPA_SIZING),
    ]
    assert sorted(dispatcher.searches) == [
        (BOTH, "code", "code_search_agent", 10),
        (BOTH, "document", "document_agent", 10),
    ]


async def test_a_code_query_puts_the_more_similar_notes_ahead_of_the_code(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    code = await _code_alone(dispatcher, CODE_QUERY, BOTH)
    notes = await _notes_alone(dispatcher, CODE_QUERY, BOTH)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(CODE_QUERY, {}, BOTH)

    sizing, web = code["results"]
    heap, port = notes["results"]
    assert set(reply) == CODE_MERGED_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "top2",
        "code_search_agent",
    )
    assert _without_gateway(reply) == _served(
        {
            **_today(code),
            "message": f"Found 4 results for '{CODE_QUERY}'",
            "results_count": 4,
            "results": [
                _tagged(heap, "document", notes),
                _tagged(sizing, "code", code),
                _tagged(port, "document", notes),
                _tagged(web, "code", code),
            ],
            "searched_with": [{"source": "document", **notes}],
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert _tagged_ids(reply["results"]) == [
        ("document", "both_heap_notes"),
        ("code", VESPA_SIZING),
        ("document", "both_port_notes"),
        ("code", WEB_SERVER),
    ]
    assert sorted(dispatcher.searches) == [
        (BOTH, "code", "code_search_agent", 10),
        (BOTH, "document", "document_agent", 10),
    ]


async def test_the_merged_hits_stop_at_top_k(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, NOTES_QUERY, BOTH, top_k=3)
    code = await _code_alone(dispatcher, NOTES_QUERY, BOTH, top_k=3)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(NOTES_QUERY, {}, BOTH, top_k=3)

    port, heap = notes["results"]
    web, _sizing = code["results"]
    assert (reply["results_count"], reply["results"]) == (
        3,
        _served(
            [
                _tagged(port, "document", notes),
                _tagged(web, "code", code),
                _tagged(heap, "document", notes),
            ]
        ),
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert reply["message"] == f"Found 3 results for '{NOTES_QUERY}'"
    assert reply["searched_with"] == _served([{"source": "code", **code}])
    assert sorted(dispatcher.searches) == [
        (BOTH, "code", "code_search_agent", 3),
        (BOTH, "document", "document_agent", 3),
    ]


async def test_the_more_similar_code_leads_the_notes_beside_the_wiki(
    stack,
):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    code = await _code_alone(dispatcher, ALL_NOTES_QUERY, ALL)
    wiki = await dispatcher._execute_search_task(
        ALL_NOTES_QUERY,
        ALL,
        3,
        modality="wiki",
        agent_name="wiki_search_agent",
        filters=CITABLE_WIKI_FILTERS,
    )
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(ALL_NOTES_QUERY, {}, ALL)

    (tide,) = notes["results"]
    gauge, crane = code["results"]
    assert set(reply) == NOTES_MERGED_KEYS | {"wiki"}
    assert _without_gateway(reply) == _served(
        {
            **_today(notes),
            "message": f"Found 3 results for '{ALL_NOTES_QUERY}'",
            "results_count": 3,
            "results": [
                _tagged(gauge, "code", code),
                _tagged(tide, "document", notes),
                _tagged(crane, "code", code),
            ],
            "searched_with": [{"source": "code", **code}],
            "wiki": {
                "agent": "wiki_search_agent",
                "profile": WIKI_PROFILE,
                "results": wiki["results"],
                "results_count": 0,
            },
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert _tagged_ids(reply["results"]) == [
        ("code", TIDE_GAUGE),
        ("document", "all_tide_notes"),
        ("code", CRANE_SCHEDULE),
    ]
    # The tenant's wiki holds filed replies and its index page, none of them a
    # page an answer may cite, so the wiki search beside the routed one finds
    # none.
    assert reply["wiki"]["results"] == []
    assert sorted(dispatcher.searches) == [
        (ALL, "code", "code_search_agent", 10),
        (ALL, "document", "document_agent", 10),
        (ALL, "wiki", "wiki_search_agent", 3),
    ]


async def test_code_the_router_binds_is_searched_with_the_notes(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    code = await _code_alone(dispatcher, BOUND_CODE_QUERY, BOTH)
    notes = await _notes_alone(dispatcher, BOUND_CODE_QUERY, BOTH)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(BOUND_CODE_QUERY, {}, BOTH)

    sizing, web = code["results"]
    heap, port = notes["results"]
    assert set(reply) == CODE_MERGED_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "bound",
        "code_search_agent",
    )
    assert _without_gateway(reply) == _served(
        {
            **_today(code),
            "message": f"Found 4 results for '{BOUND_CODE_QUERY}'",
            "results_count": 4,
            "results": [
                _tagged(sizing, "code", code),
                _tagged(heap, "document", notes),
                _tagged(port, "document", notes),
                _tagged(web, "code", code),
            ],
            "searched_with": [{"source": "document", **notes}],
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert sorted(dispatcher.searches) == [
        (BOTH, "code", "code_search_agent", 10),
        (BOTH, "document", "document_agent", 10),
    ]


async def test_a_failed_notes_search_beside_bound_code_leaves_the_code(stack):
    code = await _code_alone(_dispatcher(stack), BOUND_CODE_QUERY, BOTH)

    dead = f"http://127.0.0.1:{_free_port()}"
    with _inference_at(stack.config_manager, NOTES_SERVICE, dead):
        reply = await _dispatcher(stack)._execute_gateway_task(
            BOUND_CODE_QUERY, {}, BOTH
        )

    (paired,) = reply["searched_with"]
    told, _, _ = paired["degraded"].partition(": HTTPConnectionPool(")
    assert (paired["source"], told) == (
        "document",
        "document search failed: EncoderUnavailableError: Query encoder for "
        f"profile '{NOTES_PROFILE}' is unavailable — inference service "
        f"'{NOTES_SERVICE}' at {dead} did not serve the request: "
        f"InferenceServiceUnavailableError: {NOTES_SERVICE} at {dead} did not "
        "answer: ConnectionError",
    )
    assert _without_gateway(reply) == _served(
        {**_today(code), "searched_with": [paired]}
    )
    assert reply["results"] == _own_searches_hits(reply)


async def test_notes_the_router_binds_are_searched_alone(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, BOUND_NOTES_QUERY, BOTH)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(BOUND_NOTES_QUERY, {}, BOTH)

    assert set(reply) == DOCUMENT_REPLY_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "bound",
        "document_agent",
    )
    assert _without_gateway(reply) == _served(_today(notes))
    assert reply["results"] == _own_searches_hits(reply)
    assert _notes_ids(reply["results"]) == ["both_port_notes", "both_heap_notes"]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]


async def test_a_tenant_serving_only_code_gets_the_code_reply_alone(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    code = await _code_alone(dispatcher, CODE_QUERY, CODE_ONLY)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(CODE_QUERY, {}, CODE_ONLY)

    assert set(reply) == WIKI_REPLY_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "single_source",
        "code_search_agent",
    )
    assert _without_gateway(reply) == _served(_today(code))
    assert reply["results"] == _own_searches_hits(reply)
    assert _code_ids(reply["results"]) == [VESPA_SIZING, WEB_SERVER]
    assert dispatcher.searches == [(CODE_ONLY, "code", "code_search_agent", 10)]


async def test_a_tenant_serving_only_notes_gets_the_notes_reply_alone(stack):
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, NOTES_QUERY, NOTES_ONLY)
    dispatcher.searches.clear()

    reply = await dispatcher._execute_gateway_task(NOTES_QUERY, {}, NOTES_ONLY)

    assert set(reply) == DOCUMENT_REPLY_KEYS
    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "single_source",
        "document_agent",
    )
    assert _without_gateway(reply) == _served(_today(notes))
    assert reply["results"] == _own_searches_hits(reply)
    assert _notes_ids(reply["results"]) == ["both_port_notes", "both_heap_notes"]
    assert dispatcher.searches == [(NOTES_ONLY, "document", "document_agent", 10)]


async def test_a_failed_code_search_leaves_the_notes_and_names_the_code(stack, caplog):
    dispatcher = _dispatcher(stack)
    notes = await _notes_alone(dispatcher, NOTES_QUERY, BOTH)

    with (
        _encoder_service(delay_s=0.0) as stub,
        _inference_at(stack.config_manager, CODE_SERVICE, stub),
    ):
        reply = await _dispatcher(stack)._execute_gateway_task(NOTES_QUERY, {}, BOTH)

    reason = (
        "code search failed: EncoderUnavailableError: Query encoder for profile "
        f"'{CODE_PROFILE}' is unavailable — inference service "
        f"'{CODE_SERVICE}' did not serve the request: "
        "InferenceServiceUnavailableError"
    )
    assert set(reply) == NOTES_MERGED_KEYS
    assert _without_gateway(reply) == _served(
        {
            **_today(notes),
            "searched_with": [{"source": "code", "degraded": reason}],
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert _beside_warnings(caplog, "code") == [
        f"Code search beside the routed source degraded for tenant {BOTH}: {reason}"
    ]


async def test_a_notes_search_past_its_budget_leaves_the_code_and_names_the_notes(
    stack, monkeypatch, tmp_path
):
    budget_s = 2.0
    _grounding_budget(monkeypatch, tmp_path, budget_s)
    dispatcher = _dispatcher(stack)
    code = await _code_alone(dispatcher, CODE_QUERY, BOTH)

    with (
        _encoder_service(delay_s=budget_s + 2.0) as stub,
        _inference_at(stack.config_manager, NOTES_SERVICE, stub),
    ):
        started = time.perf_counter()
        reply = await dispatcher._execute_gateway_task(CODE_QUERY, {}, BOTH)
        elapsed = time.perf_counter() - started

    assert _without_gateway(reply) == _served(
        {
            **_today(code),
            "searched_with": [
                {
                    "source": "document",
                    "degraded": "document search timed out after 2 s",
                }
            ],
        }
    )
    assert reply["results"] == _own_searches_hits(reply)
    assert budget_s <= elapsed < budget_s + 1.5, (
        f"a {budget_s}s notes budget returned in {elapsed:.2f}s"
    )


@pytest.mark.parametrize(
    ("query", "dead_service", "held_source"),
    [(NOTES_QUERY, NOTES_SERVICE, "code"), (CODE_QUERY, CODE_SERVICE, "document")],
)
async def test_a_failed_routed_search_raises_and_cancels_the_other(
    stack, query, dead_service, held_source
):
    hold_s = 20.0
    entered = asyncio.Event()
    outcomes = []

    async def hold():
        entered.set()
        try:
            await asyncio.sleep(hold_s)
        except asyncio.CancelledError:
            outcomes.append("cancelled")
            raise
        outcomes.append("finished")

    class _HeldBesideDispatcher(AgentDispatcher):
        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            if kwargs.get("modality") == held_source:
                await hold()
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

        async def _execute_document_search_task(self, query, tenant_id, top_k):
            if held_source == "document":
                await hold()
            return await super()._execute_document_search_task(query, tenant_id, top_k)

        async def _execute_downstream_agent(self, *args, **kwargs):
            await asyncio.wait_for(entered.wait(), timeout=10)
            return await super()._execute_downstream_agent(*args, **kwargs)

    dead = f"http://127.0.0.1:{_free_port()}"
    with _inference_at(stack.config_manager, dead_service, dead):
        dispatcher = _dispatcher(stack, _HeldBesideDispatcher)
        started = time.perf_counter()
        with pytest.raises(EncoderUnavailableError) as raised:
            await dispatcher._execute_gateway_task(query, {}, BOTH)
        elapsed = time.perf_counter() - started

    profile = {NOTES_SERVICE: NOTES_PROFILE, CODE_SERVICE: CODE_PROFILE}[dead_service]
    # The notes query is embedded by the search backend, which says where; what
    # follows is the HTTP client's own wording of the refused connection.
    told, _, _ = str(raised.value).partition(": HTTPConnectionPool(")
    unserved = {
        NOTES_SERVICE: f" at {dead} did not serve the request: "
        f"InferenceServiceUnavailableError: {NOTES_SERVICE} at {dead} did not "
        "answer: ConnectionError",
        CODE_SERVICE: " did not serve the request: InferenceServiceUnavailableError",
    }[dead_service]
    assert (raised.value.service, told) == (
        dead_service,
        f"Query encoder for profile '{profile}' is unavailable — "
        f"inference service '{dead_service}'{unserved}",
    )
    assert outcomes == ["cancelled"]
    assert elapsed < hold_s


@pytest.mark.parametrize("query", [NOTES_QUERY, CODE_QUERY, BOUND_CODE_QUERY])
async def test_the_routed_search_and_the_other_run_together(stack, query):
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
            await self._meet(kwargs.get("modality"))
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

        async def _execute_document_search_task(self, query, tenant_id, top_k):
            await self._meet("document")
            return await super()._execute_document_search_task(query, tenant_id, top_k)

    dispatcher = _dispatcher(stack, _PairedDispatcher)
    # Builds the tenant's gateway and search agents before the legs are timed.
    warm = await dispatcher._execute_gateway_task(query, {}, BOTH)
    dispatcher.armed = True

    started = time.perf_counter()
    reply = await dispatcher._execute_gateway_task(query, {}, BOTH)
    elapsed = time.perf_counter() - started

    assert sorted(met) == ["code", "document"]
    assert delay_s <= elapsed < 2 * delay_s, (
        f"two legs each held {delay_s}s returned in {elapsed:.2f}s"
    )
    assert _tagged_ids(reply["results"]) == _tagged_ids(warm["results"])
    assert sorted(source for source, _ in _tagged_ids(reply["results"])) == [
        "code",
        "code",
        "document",
        "document",
    ]


async def test_concurrent_gateway_calls_each_merge_their_own_tenants_hits(stack):
    per_tenant = 4
    barrier = asyncio.Barrier(2 * per_tenant)

    class _AllInFlightDispatcher(AgentDispatcher):
        armed = False

        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            if self.armed and kwargs.get("modality") == "code":
                await asyncio.wait_for(barrier.wait(), timeout=30)
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

    dispatcher = _dispatcher(stack, _AllInFlightDispatcher)
    queries = {BOTH: NOTES_QUERY, ALL: ALL_NOTES_QUERY}
    alone = {}
    for tenant_id, query in queries.items():
        notes = await _notes_alone(dispatcher, query, tenant_id)
        code = await _code_alone(dispatcher, query, tenant_id)
        alone[tenant_id] = (notes, code)
    dispatcher.armed = True

    tenants = [BOTH, ALL] * per_tenant
    replies = await asyncio.gather(
        *(
            dispatcher._execute_gateway_task(queries[tenant_id], {}, tenant_id)
            for tenant_id in tenants
        )
    )

    both_notes, both_code = alone[BOTH]
    all_notes, all_code = alone[ALL]
    merged = {
        BOTH: [
            _tagged(both_notes["results"][0], "document", both_notes),
            _tagged(both_code["results"][0], "code", both_code),
            _tagged(both_notes["results"][1], "document", both_notes),
            _tagged(both_code["results"][1], "code", both_code),
        ],
        ALL: [
            _tagged(all_code["results"][0], "code", all_code),
            _tagged(all_notes["results"][0], "document", all_notes),
            _tagged(all_code["results"][1], "code", all_code),
        ],
    }

    # A document hit and a code hit each name their score.
    score_keys = ("relevance_score", "score")

    def _split_scores(replies_hits):
        """The hits without their scores and similarity values, and those
        numbers: queries embedded in one batch differ in the last digits of
        their vectors."""
        bare = [
            [
                {
                    **{k: v for k, v in hit.items() if k not in score_keys},
                    "similarity": hit["similarity"]["model"],
                }
                for hit in hits
            ]
            for hits in replies_hits
        ]
        return bare, [
            hit["similarity"]["value"] for hits in replies_hits for hit in hits
        ] + [
            hit[key]
            for hits in replies_hits
            for hit in hits
            for key in score_keys
            if key in hit
        ]

    answered, scores = _split_scores([reply["results"] for reply in replies])
    expected, expected_scores = _split_scores([merged[t] for t in tenants])
    assert answered == expected
    assert len(scores) == 2 * sum(len(hits) for hits in answered)
    assert scores == pytest.approx(expected_scores, abs=SCORE_REPEATABILITY)
    assert [_tagged_ids(reply["results"]) for reply in replies] == [
        [
            ("document", "both_port_notes"),
            ("code", WEB_SERVER),
            ("document", "both_heap_notes"),
            ("code", VESPA_SIZING),
        ],
        [
            ("code", TIDE_GAUGE),
            ("document", "all_tide_notes"),
            ("code", CRANE_SCHEDULE),
        ],
    ] * per_tenant


async def test_a_summary_grounds_on_the_routed_source_the_other_and_the_wiki(
    stack, ensure_served_llms
):
    from cogniverse_runtime.main import preload_served_context_windows
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    preload_served_context_windows(
        get_config(tenant_id=ALL, config_manager=stack.config_manager).get_llm_config(),
        stack.config_manager.get_system_config().inference_service_urls,
    )
    dispatcher = _dispatcher(stack)

    reply = await dispatcher._execute_gateway_task(SUMMARY_QUERY, {}, ALL)

    assert set(reply) == SUMMARY_REPLY_KEYS
    assert (
        reply["gateway"]["complexity"],
        reply["gateway"]["modality"],
        reply["gateway"]["generation_type"],
        reply["gateway"]["routed_to"],
    ) == ("simple", "code", "summary", "summarizer_agent")
    grounding = reply["grounding"]
    assert (
        grounding["modalities"],
        grounding["profiles"],
        grounding["degraded_profiles"],
        grounding["undeployed_profiles"],
        grounding["result_count"],
    ) == (
        ["code", "document", "wiki"],
        [NOTES_PROFILE, CODE_PROFILE, WIKI_PROFILE],
        [],
        [],
        # Every note, every code chunk, and every wiki session with the index
        # page.
        len(ALL_NOTES) + len(ALL_CODE) + len(ALL_PAGES) + 1,
    )


# --- A query that needs several steps: searched first, then planned ---------

PLANNED_REPLY_KEYS = DOCUMENT_REPLY_KEYS | {"plan"}
PORT_SEARCH = "web client server listening port"
HEAP_SEARCH = "vespa config server jvm heap"
FOUND_NOTES = (
    "[1] document: Web Client Notes - Web Client Notes. The web client's "
    "server listens on port 8090 behind the ingress, and its dev server "
    "proxies API calls to the runtime.\n"
    "[2] document: Vespa Sizing Notes - Vespa Sizing Notes. The Vespa config "
    "server is given a two gigabyte heap, and the content nodes keep the rest "
    "of the pod memory for attributes."
)


WEB_SERVER_TEXT = (
    'def serve_web_client(host="0.0.0.0", port=8090): """Start the web '
    'client\'s server, listening on port 8090.""" return start_server(host, port)'
)
VESPA_SIZING_TEXT = (
    'def config_server_jvm_args(heap_mb=2048): """JVM flags that give the '
    'Vespa config server a 2 GB heap.""" return [f"-Xmx{heap_mb}m", '
    'f"-Xms{heap_mb}m"]'
)


def _code_title(hit: dict) -> str:
    return f"{hit['metadata']['file_path']}:{hit['metadata']['chunk_name']}"


def _code_source(number: int, hit: dict) -> dict:
    """A cited code chunk as a written answer's ``sources`` names it."""
    return {
        "n": number,
        "source": "code",
        "id": hit["document_id"],
        "title": _code_title(hit),
    }


def _plan_answer(wants: str, *searches: tuple) -> str:
    return json.dumps(
        {
            "wants": wants,
            "searches": [{"query": q, "source": source} for q, source in searches],
        }
    )


def _written_answer(*sentences: tuple, missing: str = "") -> str:
    return json.dumps(
        {
            "sentences": [
                {"text": text, "cites": list(cites)} for text, cites in sentences
            ],
            "missing": missing,
        }
    )


def _added_answer(*sentences: tuple, missing: str = "", so_far: str = "stands") -> str:
    """What a writer adds to an answer it is sent the sentences of."""
    return json.dumps(
        {
            "so_far": so_far,
            "sentences": [
                {"text": text, "cites": list(cites)} for text, cites in sentences
            ],
            "missing": missing,
        }
    )


def _is_writer(request: dict) -> bool:
    return "[[ ## items ## ]]" in request["messages"][1]["content"]


def _lane_lm(plans: list, answers: list, events: list | None = None):
    """A recorded LM answering each planner call with the next of ``plans``
    and each writer call with the next of ``answers``."""
    plans, answers = iter(plans), iter(answers)

    def answer(request):
        writer = _is_writer(request)
        if events is not None:
            events.append(("write",) if writer else ("plan",))
        return next(answers) if writer else next(plans)

    return answer


def _answer_warnings(caplog) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.agent_dispatcher"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith("No written answer")
    ]


def _planned(reply: dict) -> tuple:
    gateway = reply["gateway"]
    return (
        gateway["complexity"],
        gateway["router_decision"],
        gateway["steps_decision"],
        gateway["routed_to"],
    )


def _plan_warnings(caplog) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.agent_dispatcher"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith("Search plan")
    ]


async def test_a_several_step_query_is_searched_then_planned_from_what_it_found(
    stack,
):
    import dspy

    events: list = []
    requests: list = []

    class _OrderedDispatcher(_RecordingDispatcher):
        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            events.append(("search", kwargs.get("modality"), query))
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

        async def _execute_document_search_task(self, query, tenant_id, top_k):
            events.append(("search", "document", query))
            return await super()._execute_document_search_task(query, tenant_id, top_k)

    answer = _lane_lm(
        [_plan_answer("written", (PORT_SEARCH, "code"), (HEAP_SEARCH, "code"))],
        [
            _written_answer(
                ("The notes give port 8090.", (2,)),
                ("The code binds the same port.", (3, 2)),
            )
        ],
        events,
    )

    dispatcher = _dispatcher(stack, _OrderedDispatcher)
    notes = await _notes_alone(dispatcher, PORT_COMPARISON, BOTH)
    port_code = await _code_alone(dispatcher, PORT_SEARCH, BOTH)
    heap_code = await _code_alone(dispatcher, HEAP_SEARCH, BOTH)
    assert (
        _notes_ids(notes["results"]),
        _code_ids(port_code["results"]),
        _code_ids(heap_code["results"]),
    ) == (
        ["both_port_notes", "both_heap_notes"],
        [WEB_SERVER, VESPA_SIZING],
        [VESPA_SIZING, WEB_SERVER],
    )
    dispatcher.searches.clear()
    events.clear()

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert set(reply) == PLANNED_REPLY_KEYS | {"written"}
    assert _planned(reply) == ("complex", "bound", "several", "search_plan_agent")
    assert events[:2] == [("search", "document", PORT_COMPARISON), ("plan",)]
    assert sorted(events[2:4]) == [
        ("search", "code", HEAP_SEARCH),
        ("search", "code", PORT_SEARCH),
    ]
    assert events[4:] == [("write",)]
    assert dispatcher.searches == [
        (BOTH, "document", "document_agent", 10),
        (BOTH, "code", "code_search_agent", 10),
        (BOTH, "code", "code_search_agent", 10),
    ]
    request, write = requests
    assert write["messages"][1]["content"] == (
        f"[[ ## request ## ]]\n{PORT_COMPARISON}\n\n"
        "[[ ## items ## ]]\n"
        f"[1] code: {_code_title(port_code['results'][1])} - {VESPA_SIZING_TEXT}\n"
        f"[2] {FOUND_NOTES.split(chr(10))[0][4:]}\n"
        f"[3] code: {_code_title(port_code['results'][0])} - {WEB_SERVER_TEXT}\n"
        f"[4] {FOUND_NOTES.split(chr(10))[1][4:]}\n\n"
        "Respond with a JSON object in the following order of fields: "
        "`sentences` (must be formatted as a valid Python "
        "list[CitedSentence]), then `missing`."
    )
    assert reply["written"] == {
        "status": "written",
        "text": ("The notes give port 8090. [2] The code binds the same port. [2][3]"),
        "sentences": [
            {"text": "The notes give port 8090.", "cites": [2]},
            {"text": "The code binds the same port.", "cites": [2, 3]},
        ],
        "sources": [
            {
                "n": 2,
                "source": "document",
                "id": "both_port_notes",
                "title": "Web Client Notes",
            },
            _code_source(3, port_code["results"][0]),
        ],
        "missing": "",
    }
    assert request["messages"][1]["content"].startswith(
        "[[ ## collections ## ]]\n"
        "document = Documents: PDFs and scanned pages such as forms, letters, "
        "reports and papers, with text, tables and charts\n"
        "code = Code: a software project's source files, with functions, "
        "classes, settings and comments\n\n"
        f"[[ ## request ## ]]\n{PORT_COMPARISON}\n\n"
        f"[[ ## found ## ]]\n{FOUND_NOTES}\n\n"
        "[[ ## past_outcomes ## ]]\n\n\n"
        "[[ ## missing ## ]]\n\n\n"
    )
    assert reply["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [
            {"query": PORT_SEARCH, "source": "code", "results_count": 2},
            {"query": HEAP_SEARCH, "source": "code", "results_count": 2},
        ],
        "refused": [],
    }
    # Each code chunk is in both planned searches and is ranked at the one it
    # is more similar to.
    assert _tagged_ids(reply["results"]) == TWO_ROUNDS
    assert (reply["results_count"], reply["message"]) == (
        4,
        f"Found 4 results for '{PORT_COMPARISON}'",
    )
    assert reply["results"] == _served(
        [
            _tagged(port_code["results"][1], "code", port_code),
            _tagged(notes["results"][0], "document", notes),
            _tagged(port_code["results"][0], "code", port_code),
            _tagged(notes["results"][1], "document", notes),
        ]
    )


async def test_a_plan_with_no_further_search_replies_with_the_first_search(stack):
    import dspy

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, PORT_COMPARISON, BOTH)
    dispatcher.searches.clear()

    with recorded_completion_lm(_plan_answer("list")) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert {
        k: v for k, v in _without_gateway(reply).items() if k != "span_id"
    } == _served(
        {
            **{k: v for k, v in _today(notes).items() if k != "span_id"},
            "downstream_result": reply["downstream_result"],
            "message": f"Found 2 results for '{PORT_COMPARISON}'",
            "results": [_tagged(hit, "document", reply) for hit in notes["results"]],
            "plan": {
                "status": "planned",
                "wants": "list",
                "searches": [],
                "refused": [],
            },
        }
    )
    assert reply["downstream_result"]["results"] == _served(notes["results"])


async def test_a_planned_search_in_a_source_the_tenant_lacks_is_refused(stack):
    import dspy

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    answer = _plan_answer("list", ("server startup chime", "audio"))

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert reply["plan"] == {
        "status": "planned",
        "wants": "list",
        "searches": [],
        "refused": [{"query": "server startup chime", "source": "audio"}],
    }
    assert _tagged_ids(reply["results"]) == [
        ("document", "both_port_notes"),
        ("document", "both_heap_notes"),
    ]


async def test_the_planned_searches_run_together(stack):
    import dspy

    delay_s = 2.0
    barrier = asyncio.Barrier(2)
    met = []

    class _PairedDispatcher(AgentDispatcher):
        async def _execute_search_task(self, query, tenant_id, top_k, **kwargs):
            await asyncio.wait_for(barrier.wait(), timeout=10)
            met.append(query)
            await asyncio.sleep(delay_s)
            return await super()._execute_search_task(query, tenant_id, top_k, **kwargs)

    dispatcher = _dispatcher(stack, _PairedDispatcher)
    answer = _plan_answer("list", (PORT_SEARCH, "code"), (HEAP_SEARCH, "code"))

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        started = time.perf_counter()
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)
        elapsed = time.perf_counter() - started

    assert sorted(met) == [HEAP_SEARCH, PORT_SEARCH]
    assert delay_s <= elapsed < 2 * delay_s, (
        f"two planned searches each held {delay_s}s returned in {elapsed:.2f}s"
    )
    assert _tagged_ids(reply["results"]) == TWO_ROUNDS


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (RECORDED_REFUSAL, "the planner answered outside its schema"),
        (
            _plan_answer("list", ("the quarterly numbers", "spreadsheet")),
            "the planner answered outside its schema",
        ),
    ],
    ids=["refusal", "unknown-source"],
)
async def test_a_plan_the_planner_cannot_give_leaves_the_first_search_and_says_why(
    stack, caplog, content, reason
):
    import dspy

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, PORT_COMPARISON, BOTH)
    dispatcher.searches.clear()

    with caplog.at_level(logging.WARNING):
        with recorded_completion_lm(content) as lm, dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert _planned(reply) == ("complex", "bound", "several", "search_plan_agent")
    assert {
        k: v for k, v in _without_gateway(reply).items() if k != "span_id"
    } == _served(
        {
            **{k: v for k, v in _today(notes).items() if k != "span_id"},
            "downstream_result": reply["downstream_result"],
            "plan": {"status": "unavailable", "reason": reason},
        }
    )
    assert reply["results"] == _served(notes["results"])
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert _plan_warnings(caplog) == [
        f"Search plan unavailable for tenant {BOTH}; replying with the first "
        f"search: {reason}"
    ]


async def test_a_planner_that_is_down_leaves_the_first_search_and_names_the_failure(
    stack,
):
    import dspy

    lm = dspy.LM(
        model="openai/dead",
        api_base="http://127.0.0.1:9/v1",
        api_key="not-required",
        cache=False,
        num_retries=0,
        timeout=3,
    )
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert reply["plan"] == {
        "status": "unavailable",
        "reason": (
            "LMTransportError: [openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        ),
    }
    assert _notes_ids(reply["results"]) == ["both_port_notes", "both_heap_notes"]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]


async def test_a_planner_past_its_budget_leaves_the_first_search(stack, monkeypatch):
    import dspy

    from cogniverse_runtime import agent_dispatcher

    budget_s = 1.0
    monkeypatch.setattr(agent_dispatcher, "SEARCH_PLAN_BUDGET_S", budget_s)

    def slow(_request):
        time.sleep(budget_s + 3.0)
        return _plan_answer("list", (PORT_SEARCH, "code"))

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    # Builds the tenant's agents before the plan is timed.
    with recorded_completion_lm(_plan_answer("list")) as lm, dspy.context(lm=lm):
        await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)
    dispatcher.searches.clear()

    with recorded_completion_lm(slow) as lm, dspy.context(lm=lm):
        started = time.perf_counter()
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)
        elapsed = time.perf_counter() - started

    assert reply["plan"] == {"status": "unavailable", "reason": "no plan within 1 s"}
    assert _notes_ids(reply["results"]) == ["both_port_notes", "both_heap_notes"]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert budget_s <= elapsed < budget_s + 2.0, (
        f"a {budget_s}s plan budget returned in {elapsed:.2f}s"
    )


async def test_a_planned_search_that_fails_is_named_and_the_rest_reply(stack, caplog):
    import dspy

    answer = _plan_answer("list", (PORT_SEARCH, "code"))
    reason = (
        "code search failed: EncoderUnavailableError: Query encoder for profile "
        f"'{CODE_PROFILE}' is unavailable — inference service "
        f"'{CODE_SERVICE}' did not serve the request: "
        "InferenceServiceUnavailableError"
    )

    with (
        _encoder_service(delay_s=0.0) as stub,
        _inference_at(stack.config_manager, CODE_SERVICE, stub),
        recorded_completion_lm(answer) as lm,
        dspy.context(lm=lm),
    ):
        reply = await _dispatcher(stack)._execute_gateway_task(
            PORT_COMPARISON, {}, BOTH
        )

    assert reply["plan"] == {
        "status": "planned",
        "wants": "list",
        "searches": [{"query": PORT_SEARCH, "source": "code", "degraded": reason}],
        "refused": [],
    }
    assert _tagged_ids(reply["results"]) == [
        ("document", "both_port_notes"),
        ("document", "both_heap_notes"),
    ]
    assert _beside_warnings(caplog, "code") == [
        f"Code search beside the routed source degraded for tenant {BOTH}: {reason}"
    ]


async def test_concurrent_several_step_queries_each_get_their_own_plan(stack):
    """Eight requests, all at the planner together: each reply carries the
    plan made for its own request and the hits of its own searches."""
    import dspy

    per_query = 4
    barrier = asyncio.Barrier(2 * per_query)
    loop = asyncio.get_running_loop()
    planned = {PORT_COMPARISON: PORT_SEARCH, HEAP_COMPARISON: HEAP_SEARCH}

    def answer(request):
        asyncio.run_coroutine_threadsafe(barrier.wait(), loop).result(timeout=60)
        user = request["messages"][1]["content"]
        [asked] = [query for query in planned if f"\n{query}\n" in user]
        return _plan_answer("list", (planned[asked], "code"))

    dispatcher = _dispatcher(stack)
    queries = [PORT_COMPARISON, HEAP_COMPARISON] * per_query

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        # Equal requests would share one call; all eight have to be made.
        lm.response_cache_enabled = False
        replies = await asyncio.gather(
            *(dispatcher._execute_gateway_task(query, {}, BOTH) for query in queries)
        )

    assert [reply["plan"]["searches"] for reply in replies] == [
        [{"query": planned[query], "source": "code", "results_count": 2}]
        for query in queries
    ]
    merged = {
        PORT_COMPARISON: [
            ("document", "both_port_notes"),
            ("code", WEB_SERVER),
            ("document", "both_heap_notes"),
            ("code", VESPA_SIZING),
        ],
        HEAP_COMPARISON: [
            ("code", VESPA_SIZING),
            ("document", "both_heap_notes"),
            ("code", WEB_SERVER),
            ("document", "both_port_notes"),
        ],
    }
    assert [_tagged_ids(reply["results"]) for reply in replies] == [
        merged[query] for query in queries
    ]


async def test_past_outcomes_that_cannot_be_read_leave_the_first_search(
    stack, monkeypatch
):
    import dspy

    from cogniverse_agents.search_plan_agent import SearchPlanAgent

    async def unreadable(self, query, tenant_id):
        raise ConnectionError("memory store unreachable")

    monkeypatch.setattr(SearchPlanAgent, "past_outcomes", unreadable)
    requests: list = []
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    answer = _plan_answer("list", (PORT_SEARCH, "code"))

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert reply["plan"] == {
        "status": "unavailable",
        "reason": "ConnectionError: memory store unreachable",
    }
    assert requests == []
    assert _notes_ids(reply["results"]) == ["both_port_notes", "both_heap_notes"]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]


async def test_the_planner_reads_the_wiki_beside_and_the_wiki_stays_its_own_block(
    stack,
):
    import dspy

    plans: list = []

    def answer(request):
        user = request["messages"][-1]["content"]
        if "[[ ## found ## ]]" not in user:
            # The wiki search's own query rewrite.
            return RECORDED_REFUSAL
        plans.append(user)
        return _plan_answer("list", ("tide gauge poll interval", "code"))

    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(TIDE_COMPARISON, {}, ALL)

    assert set(reply) == PLANNED_REPLY_KEYS | {"wiki"}
    assert _planned(reply) == ("complex", "bound", "several", "search_plan_agent")
    assert (reply["wiki"]["agent"], reply["wiki"]["results_count"]) == (
        "wiki_search_agent",
        0,
    )
    [plan] = plans
    found = plan.split("[[ ## found ## ]]\n")[1].split("\n\n[[ ## past_outcomes")[0]
    assert [line.split(": ")[0] for line in found.split("\n")] == ["[1] document"]
    assert found.split("\n")[0] == (
        "[1] document: Harbour Office Notes - Harbour Office Notes. The tide "
        "gauge service polls the harbour sensor every ninety seconds and keeps "
        "a week of readings."
    )
    assert sorted(dispatcher.searches) == [
        (ALL, "code", "code_search_agent", 10),
        (ALL, "document", "document_agent", 10),
        (ALL, "wiki", "wiki_search_agent", 3),
    ]
    assert reply["plan"] == {
        "status": "planned",
        "wants": "list",
        "searches": [
            {"query": "tide gauge poll interval", "source": "code", "results_count": 2}
        ],
        "refused": [],
    }
    assert _tagged_ids(reply["results"]) == [
        ("code", TIDE_GAUGE),
        ("document", "all_tide_notes"),
        ("code", CRANE_SCHEDULE),
    ]


# What the first notes hit alone does not say, and the second one does.
HEAP_MISSING = "the two gigabyte heap the Vespa config server is given"
HEAP_FOUND = {"query": HEAP_MISSING, "source": "document", "results_count": 1}
PORT_PLAN = _plan_answer("written", (PORT_SEARCH, "code"))
NOTES_PLAN = _plan_answer("written")
PORT_SOURCE = {
    "n": 1,
    "source": "document",
    "id": "both_port_notes",
    "title": "Web Client Notes",
}
HEAP_SOURCE = {
    "n": 1,
    "source": "document",
    "id": "both_heap_notes",
    "title": "Vespa Sizing Notes",
}
PORT_ANSWER = {
    "status": "written",
    "text": "The web client's server listens on port 8090. [1]",
    "sentences": [
        {"text": "The web client's server listens on port 8090.", "cites": [1]}
    ],
    "sources": [
        {
            "n": 1,
            "source": "document",
            "id": "both_port_notes",
            "title": "Web Client Notes",
        }
    ],
    "missing": HEAP_MISSING,
}
ONE_ROUND = [
    ("document", "both_port_notes"),
    ("code", WEB_SERVER),
    ("document", "both_heap_notes"),
    ("code", VESPA_SIZING),
]
TWO_ROUNDS = [
    ("code", VESPA_SIZING),
    ("document", "both_port_notes"),
    ("code", WEB_SERVER),
    ("document", "both_heap_notes"),
]
# The searches of a request whose code search was planned and whose answer was
# then missing ``HEAP_MISSING``.
HEAP_SEARCHED_AGAIN = (
    (PORT_COMPARISON, "document"),
    (PORT_SEARCH, "code"),
    (HEAP_MISSING, "document"),
    (HEAP_MISSING, "code"),
)
HEAP_THEN_PORT = [("document", "both_heap_notes"), ("document", "both_port_notes")]
ADDS_PROMPT_END = (
    "Respond with a JSON object in the following order of fields: `so_far` "
    "(must be formatted as a valid Python Literal['stands', 'contradicted']), "
    "then `sentences` (must be formatted as a valid Python "
    "list[CitedSentence]), then `missing`."
)


# Where the router sends what an answer is missing, read after the answer's
# sentences: the heap to the notes, the start function to the code. It has no
# answer about the restart time.
START_MISSING = "the function that starts the web client's server"
RESTART_MISSING = "how long the web client's server takes to restart"
STARTS_IT = "serve_web_client starts the web client's server."
# Answered by the sizing note alone; the router sends it to the code.
MEMORY_MISSING = (
    "Vespa sizing notes: the pod memory the content nodes keep for attributes"
)
ANSWERS.update(
    {
        f"{ROUTER_QUERY_PREFIX}{HEAP_MISSING}": {"document": 0.95, "code": 0.05},
        f"{ROUTER_QUERY_PREFIX}{PORT_ANSWER['sentences'][0]['text']} {HEAP_MISSING}": {
            "document": 0.95,
            "code": 0.05,
        },
        f"{ROUTER_QUERY_PREFIX}{PORT_ANSWER['sentences'][0]['text']} {START_MISSING}": {
            "document": 0.04,
            "code": 0.96,
        },
        f"{ROUTER_QUERY_PREFIX}{STARTS_IT} {MEMORY_MISSING}": {
            "document": 0.04,
            "code": 0.96,
        },
    }
)


def _port_answer(missing: str = HEAP_MISSING, item: int = 1) -> str:
    return _written_answer(
        ("The web client's server listens on port 8090.", (item,)), missing=missing
    )


async def _most_similar_first(dispatcher, *searches: tuple) -> list:
    """The tagged ids of ``(query, source)`` searches run on their own, each
    item at the search it is most similar to."""
    best: dict = {}
    for query, source in searches:
        alone = _notes_alone if source == "document" else _code_alone
        hits = (await alone(dispatcher, query, BOTH))["results"]
        ids = _notes_ids(hits) if source == "document" else _code_ids(hits)
        for item, hit in zip(ids, hits):
            value = hit["similarity"]["value"]
            best[source, item] = max(value, best.get((source, item), value))
    return sorted(best, key=lambda item: -best[item])


def _remembered_plans(monkeypatch) -> list:
    from cogniverse_agents.search_plan_agent import SearchPlanAgent

    remembered: list = []
    monkeypatch.setattr(
        SearchPlanAgent,
        "remember_plan",
        lambda self, query, tenant_id, searched: remembered.append(
            (query, tenant_id, searched)
        ),
    )
    return remembered


async def test_an_answer_missing_a_piece_gets_one_more_search_and_sentences(
    stack, monkeypatch
):
    """What the answer is missing is searched for as the writer put it, in the
    source the request searched, with no second plan."""
    import dspy

    requests: list = []
    events: list = []
    remembered = _remembered_plans(monkeypatch)
    heap = "The config server has a two gigabyte heap."
    answer = _lane_lm(
        [NOTES_PLAN],
        [_port_answer(), _added_answer((heap, (1,)))],
        events,
    )
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    first = await _notes_alone(dispatcher, PORT_COMPARISON, BOTH, 1)
    second = await _notes_alone(dispatcher, HEAP_MISSING, BOTH, 1)
    assert (_notes_ids(first["results"]), _notes_ids(second["results"])) == (
        ["both_port_notes"],
        ["both_heap_notes"],
    )
    dispatcher.searches.clear()

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH, 1)

    assert events == [("plan",), ("write",), ("write",)]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 1)] * 2
    # The writer is sent its sentence, what it lacks and the new note alone:
    # the one it has read is not sent again.
    assert requests[2]["messages"][1]["content"] == (
        f"[[ ## request ## ]]\n{PORT_COMPARISON}\n\n"
        "[[ ## answer_so_far ## ]]\n"
        "The web client's server listens on port 8090.\n\n"
        f"[[ ## lacking ## ]]\n{HEAP_MISSING}\n\n"
        "[[ ## items ## ]]\n"
        f"[1] {FOUND_NOTES.split(chr(10))[1][4:]}\n\n"
        f"{ADDS_PROMPT_END}"
    )
    assert reply["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [HEAP_FOUND],
        "refused": [],
    }
    assert _tagged_ids(reply["results"]) == HEAP_THEN_PORT
    assert reply["written"] == {
        "status": "written",
        "text": f"The web client's server listens on port 8090. [2] {heap} [1]",
        "sentences": [
            {"text": "The web client's server listens on port 8090.", "cites": [2]},
            {"text": heap, "cites": [1]},
        ],
        "sources": [HEAP_SOURCE, {**PORT_SOURCE, "n": 2}],
        "missing": "",
    }
    assert remembered == [
        (
            PORT_COMPARISON,
            BOTH,
            [("document", PORT_COMPARISON, 1), ("document", HEAP_MISSING, 1)],
        )
    ]


async def test_further_searches_that_find_nothing_unread_leave_the_first_answer(
    stack, monkeypatch
):
    import dspy

    requests: list = []
    events: list = []
    remembered = _remembered_plans(monkeypatch)
    # The two searches of the first round found every note and code chunk.
    answer = _lane_lm([PORT_PLAN], [_port_answer()], events)
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert events == [("plan",), ("write",)]
    # What the writer had read, so the further searches bring it nothing.
    items = _section(requests[1]["messages"][1]["content"], "items")
    assert [line.split(": ")[0] for line in items] == [
        "[1] document",
        "[2] code",
        "[3] document",
        "[4] code",
    ]
    assert dispatcher.searches[:2] == [
        (BOTH, "document", "document_agent", 10),
        (BOTH, "code", "code_search_agent", 10),
    ]
    assert sorted(dispatcher.searches[2:]) == [
        (BOTH, "code", "code_search_agent", 10),
        (BOTH, "document", "document_agent", 10),
    ]
    assert reply["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [
            {"query": PORT_SEARCH, "source": "code", "results_count": 2},
            {"query": HEAP_MISSING, "source": "document", "results_count": 2},
            {"query": HEAP_MISSING, "source": "code", "results_count": 2},
        ],
        "refused": [],
    }
    assert _tagged_ids(reply["results"]) == ONE_ROUND
    assert reply["written"] == PORT_ANSWER
    assert remembered == [
        (
            PORT_COMPARISON,
            BOTH,
            [
                ("document", PORT_COMPARISON, 2),
                ("code", PORT_SEARCH, 2),
                ("document", HEAP_MISSING, 2),
                ("code", HEAP_MISSING, 2),
            ],
        )
    ]


async def test_an_answer_still_missing_a_piece_after_one_more_round_names_it(stack):
    import dspy

    requests: list = []
    answer = _lane_lm(
        [NOTES_PLAN, _plan_answer("written", ("heap again", "code"))],
        [_port_answer(), _added_answer(missing="who chose the heap"), _port_answer()],
    )
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH, 1)

    assert [_is_writer(request) for request in requests] == [False, True, True]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 1)] * 2
    assert _tagged_ids(reply["results"]) == HEAP_THEN_PORT
    assert reply["written"] == {
        "status": "written",
        "text": "The web client's server listens on port 8090. [2]",
        "sentences": [
            {"text": "The web client's server listens on port 8090.", "cites": [2]}
        ],
        "sources": [
            {
                "n": 2,
                "source": "document",
                "id": "both_port_notes",
                "title": "Web Client Notes",
            }
        ],
        "missing": "who chose the heap",
    }


async def test_hits_that_answer_nothing_get_one_more_round_and_then_an_answer(stack):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    ranked = await _most_similar_first(dispatcher, *HEAP_SEARCHED_AGAIN)
    # The function documented as giving that heap is nearer to what is missing
    # than the note, which also speaks of the content nodes.
    assert ranked[0] == ("code", VESPA_SIZING)
    note = ranked.index(("document", "both_heap_notes")) + 1
    answer = _lane_lm(
        [PORT_PLAN],
        [
            _written_answer(missing=HEAP_MISSING),
            _written_answer(("The notes give a two gigabyte heap.", (note,))),
        ],
    )

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert [_is_writer(request) for request in requests] == [False, True, True]
    items = _section(requests[2]["messages"][1]["content"], "items")
    assert [line.split(": ")[0] for line in items] == [
        f"[{number}] {source}" for number, (source, _) in enumerate(ranked, start=1)
    ]
    assert items[note - 1] == f"[{note}] {FOUND_NOTES.split(chr(10))[1][4:]}"
    assert _tagged_ids(reply["results"]) == ranked
    assert reply["written"] == {
        "status": "written",
        "text": f"The notes give a two gigabyte heap. [{note}]",
        "sentences": [{"text": "The notes give a two gigabyte heap.", "cites": [note]}],
        "sources": [{**HEAP_SOURCE, "n": note}],
        "missing": "",
    }


@pytest.mark.parametrize(
    "second, missing, searched_again",
    [
        (_written_answer(missing="who chose the heap"), "who chose the heap", True),
        (RECORDED_REFUSAL, HEAP_MISSING, False),
    ],
)
async def test_hits_that_still_answer_nothing_name_what_is_missing(
    stack, second, missing, searched_again
):
    import dspy

    answer = _lane_lm([PORT_PLAN], [_written_answer(missing=HEAP_MISSING), second])
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    ranked = await _most_similar_first(dispatcher, *HEAP_SEARCHED_AGAIN)
    dispatcher.searches.clear()

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert sorted(dispatcher.searches) == [
        *[(BOTH, "code", "code_search_agent", 10)] * 2,
        *[(BOTH, "document", "document_agent", 10)] * 2,
    ]
    assert reply["written"] == {"status": "unanswered", "missing": missing}
    assert _tagged_ids(reply["results"]) == (ranked if searched_again else ONE_ROUND)
    assert reply["message"] == f"Found 4 results for '{PORT_COMPARISON}'"


async def test_a_second_plan_with_nothing_new_to_search_leaves_the_first_answer(stack):
    """An answer missing what was already searched for asks the planner, whose
    repeat of that search is not run."""
    import dspy

    requests: list = []
    repeat = _plan_answer("written", (PORT_COMPARISON, "document"))
    answer = _lane_lm(
        [NOTES_PLAN, repeat], [_port_answer(PORT_COMPARISON), _port_answer("never")]
    )
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert [_is_writer(request) for request in requests] == [False, True, False]
    again = requests[2]["messages"][1]["content"]
    assert "\n".join(_section(again, "found")) == FOUND_NOTES
    assert f"[[ ## missing ## ]]\n{PORT_COMPARISON}\n\nRespond with" in again
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert reply["plan"]["searches"] == []
    assert _tagged_ids(reply["results"]) == PORT_NOTES
    assert reply["written"] == {**PORT_ANSWER, "missing": PORT_COMPARISON}


@pytest.mark.parametrize(
    "second, why",
    [
        (RECORDED_REFUSAL, "the writer answered outside its schema"),
        (
            _added_answer(("The heap is two gigabytes.", (7,))),
            "the answer was not cited: a sentence cites [7] outside the 1 "
            "items given: 'The heap is two gigabytes.'",
        ),
        (
            _added_answer(("The heap is two gigabytes.", (1,)), ("Heaps matter.", ())),
            "the answer was not cited: a sentence cites no item: 'Heaps matter.'",
        ),
    ],
)
async def test_a_second_answer_that_fails_leaves_the_first_answer_and_its_hits(
    stack, caplog, second, why
):
    import dspy

    answer = _lane_lm([NOTES_PLAN], [_port_answer(), second])
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        with caplog.at_level(logging.WARNING, logger="cogniverse_runtime"):
            reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH, 1)

    assert dispatcher.searches == [(BOTH, "document", "document_agent", 1)] * 2
    assert reply["plan"]["searches"] == [HEAP_FOUND]
    assert _tagged_ids(reply["results"]) == PORT_NOTES[:1]
    assert reply["written"] == PORT_ANSWER
    assert _answer_warnings(caplog) == [
        f"No written answer for tenant {BOTH}; replying with the hits: {why}"
    ]


@pytest.mark.parametrize(
    "written, why",
    [
        (RECORDED_REFUSAL, "the writer answered outside its schema"),
        (
            _written_answer(("Port 8090.", (1,)), ("Ports matter.", ())),
            "the answer was not cited: a sentence cites no item: 'Ports matter.'",
        ),
        (
            _written_answer(("Port 8090.", (5,))),
            "the answer was not cited: a sentence cites [5] outside the 4 "
            "items given: 'Port 8090.'",
        ),
    ],
)
async def test_an_answer_the_writer_cannot_give_leaves_the_hits_and_says_why(
    stack, caplog, written, why
):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(_lane_lm([PORT_PLAN], [written]), requests) as lm:
        with dspy.context(lm=lm):
            with caplog.at_level(logging.WARNING, logger="cogniverse_runtime"):
                reply = await dispatcher._execute_gateway_task(
                    PORT_COMPARISON, {}, BOTH
                )

    assert [_is_writer(request) for request in requests] == [False, True]
    assert set(reply) == PLANNED_REPLY_KEYS | {"written"}
    assert reply["written"] == {"status": "unavailable", "reason": why}
    assert _tagged_ids(reply["results"]) == ONE_ROUND
    assert reply["message"] == f"Found 4 results for '{PORT_COMPARISON}'"
    assert _answer_warnings(caplog) == [
        f"No written answer for tenant {BOTH}; replying with the hits: {why}"
    ]


async def test_a_writer_that_is_down_leaves_the_hits_and_names_the_failure(stack):
    import dspy

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    with recorded_completion_lm(PORT_PLAN) as lm, dspy.context(lm=lm):
        planned = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)
    dead = dspy.LM(
        model="openai/dead",
        api_base="http://127.0.0.1:9/v1",
        api_key="not-required",
        cache=False,
        num_retries=0,
        timeout=3,
    )

    with dspy.context(lm=dead):
        written = await dispatcher._cited_answer(
            PORT_COMPARISON,
            planned["results"],
            BOTH,
            None,
            "",
            shipped_endpoint(SHIPPED_WRITER),
        )

    assert written == {
        "status": "unavailable",
        "reason": (
            "LMTransportError: [openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        ),
    }


async def test_a_writer_past_its_budget_leaves_the_hits(stack, monkeypatch):
    import dspy

    from cogniverse_runtime import agent_dispatcher

    budget_s = 1.0
    monkeypatch.setattr(agent_dispatcher, "CITED_ANSWER_BUDGET_S", budget_s)

    def slow(request):
        if not _is_writer(request):
            return PORT_PLAN
        time.sleep(budget_s + 3.0)
        return _port_answer("")

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    # Builds the tenant's agents before the answer is timed.
    with recorded_completion_lm(_lane_lm([PORT_PLAN], [_port_answer("")])) as lm:
        with dspy.context(lm=lm):
            await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    with recorded_completion_lm(slow) as lm, dspy.context(lm=lm):
        started = time.perf_counter()
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)
        elapsed = time.perf_counter() - started

    assert reply["written"] == {
        "status": "unavailable",
        "reason": "no answer within 1 s",
    }
    assert _tagged_ids(reply["results"]) == ONE_ROUND
    assert budget_s <= elapsed < budget_s + 2.5, (
        f"a {budget_s}s answer budget returned in {elapsed:.2f}s"
    )


async def test_nothing_found_is_answered_without_calling_the_writer(stack):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack)

    with recorded_completion_lm(_port_answer(""), requests) as lm:
        with dspy.context(lm=lm):
            written = await dispatcher._cited_answer(
                PORT_COMPARISON, [], BOTH, None, "", shipped_endpoint(SHIPPED_WRITER)
            )

    assert written == {"status": "not_found"}
    assert requests == []


async def test_a_plan_that_wants_the_items_calls_no_writer(stack):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack)
    answer = _plan_answer("list", (PORT_SEARCH, "code"))

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_COMPARISON, {}, BOTH)

    assert set(reply) == PLANNED_REPLY_KEYS
    assert [_is_writer(request) for request in requests] == [False]


async def test_concurrent_written_answers_each_cite_their_own_hits(stack):
    """Eight requests, all at the writer together: each reply carries the
    answer written from its own request's hits."""
    import dspy

    per_query = 4
    barrier = asyncio.Barrier(2 * per_query)
    loop = asyncio.get_running_loop()
    planned = {PORT_COMPARISON: PORT_SEARCH, HEAP_COMPARISON: HEAP_SEARCH}

    def answer(request):
        user = request["messages"][1]["content"]
        [asked] = [query for query in planned if f"\n{query}\n" in user]
        if not _is_writer(request):
            return _plan_answer("written", (planned[asked], "code"))
        asyncio.run_coroutine_threadsafe(barrier.wait(), loop).result(timeout=60)
        return _written_answer((f"Answer to: {asked}", (1,)))

    dispatcher = _dispatcher(stack)
    heap_code = await _code_alone(dispatcher, HEAP_SEARCH, BOTH)
    first = {
        PORT_COMPARISON: ("document", "both_port_notes"),
        HEAP_COMPARISON: ("code", heap_code["results"][0]["document_id"]),
    }
    queries = [PORT_COMPARISON, HEAP_COMPARISON] * per_query

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        # Equal requests would share one call; all eight have to be made.
        lm.response_cache_enabled = False
        replies = await asyncio.gather(
            *(dispatcher._execute_gateway_task(query, {}, BOTH) for query in queries)
        )

    assert [
        (
            reply["written"]["text"],
            [
                (source["source"], source["id"])
                for source in reply["written"]["sources"]
            ],
        )
        for reply in replies
    ] == [(f"Answer to: {query} [1]", [first[query]]) for query in queries]


def _section(prompt: str, name: str) -> list:
    return prompt.split(f"[[ ## {name} ## ]]\n")[1].split("\n\n")[0].split("\n")


async def test_the_writer_and_the_second_plan_read_no_filed_or_index_page(stack):
    """What the answer is missing is the request itself, searched already, so
    the planner is asked again."""
    import dspy

    prompts: list = []
    gauge = "The tide gauge polls the harbour sensor every ninety seconds."

    def answer(request):
        user = request["messages"][-1]["content"]
        if _is_writer(request):
            prompts.append(("write", user))
            return _written_answer((gauge, (1,)), missing=TIDE_COMPARISON)
        if "[[ ## found ## ]]" not in user:
            # The wiki search's own query rewrite.
            return RECORDED_REFUSAL
        prompts.append(("plan", user))
        if len(prompts) == 1:
            return _plan_answer("written", ("tide gauge poll", "wiki"))
        return _plan_answer("written")

    dispatcher = _dispatcher(stack)

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(TIDE_COMPARISON, {}, ALL)

    assert [kind for kind, _ in prompts] == ["plan", "write", "plan"]
    assert [
        (hit["source"], flat.get("page_type"), flat.get("origin"))
        for hit in reply["results"]
        for flat in (_flatten_search_hit(hit),)
    ] == [("document", None, None)]
    # The wiki holds no page an answer may cite, so neither the wiki search
    # beside the routed one nor the planned one finds any.
    assert reply["wiki"]["results"] == []
    assert _section(prompts[1][1], "items") == [
        "[1] document: Harbour Office Notes - Harbour Office Notes. The tide "
        "gauge service polls the harbour sensor every ninety seconds and keeps "
        "a week of readings."
    ]
    assert _section(prompts[2][1], "found") == _section(prompts[1][1], "items")
    assert reply["written"] == {
        "status": "written",
        "text": f"{gauge} [1]",
        "sentences": [{"text": gauge, "cites": [1]}],
        "sources": [
            {
                "n": 1,
                "source": "document",
                "id": "all_tide_notes",
                "title": "Harbour Office Notes",
            }
        ],
        "missing": TIDE_COMPARISON,
    }


async def test_a_saved_page_beside_the_routed_search_reaches_the_writer(stack):
    import dspy

    serviced = "The tide gauge is serviced every second Friday by the electrician."
    prompts: list = []

    def answer(request):
        user = request["messages"][-1]["content"]
        if _is_writer(request):
            prompts.append(user)
            return _written_answer((serviced, (2,)))
        if "[[ ## found ## ]]" not in user:
            # The wiki search's own query rewrite.
            return RECORDED_REFUSAL
        return _plan_answer("written")

    wiki = stack.wiki_managers(ALL)
    schema = f"{WIKI_SCHEMA}_{ALL.replace(':', '_')}"
    saved = wiki.save_session(
        query="how often is the tide gauge serviced",
        response=serviced,
        entities=[],
        agent_name="search_agent",
    )
    try:
        _wait_for_documents(stack.http_port, schema, len(ALL_PAGES) + 2)
        dispatcher = _dispatcher(stack)
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(TIDE_COMPARISON, {}, ALL)
    finally:
        wiki.delete_page(saved.doc_id)
        _wait_for_documents(stack.http_port, schema, len(ALL_PAGES) + 1)

    title = "Session — how often is the tide gauge serviced"
    assert reply["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [],
        "refused": [],
    }
    assert _section(prompts[0], "items") == [
        "[1] document: Harbour Office Notes - Harbour Office Notes. The tide "
        "gauge service polls the harbour sensor every ninety seconds and keeps "
        "a week of readings.",
        f"[2] wiki: {title} - {serviced}",
    ]
    assert [
        (hit["source"], _flatten_search_hit(hit).get("origin"))
        for hit in reply["results"]
    ] == [("document", None), ("wiki", "saved")]
    assert [
        (flat.get("page_type"), flat.get("origin"))
        for hit in reply["wiki"]["results"]
        for flat in (_flatten_search_hit(hit),)
    ] == [("session", "saved")]
    assert reply["written"] == {
        "status": "written",
        "text": f"{serviced} [2]",
        "sentences": [{"text": serviced, "cites": [2]}],
        "sources": [
            {
                "n": 2,
                "source": "wiki",
                "id": f"id:wiki_content:{schema}::{saved.doc_id}",
                "title": title,
            }
        ],
        "missing": "",
    }


async def test_only_filed_and_index_pages_are_unanswered_without_the_writer(stack):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack)
    with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
        wiki = await dispatcher._execute_search_task(
            ALL_NOTES_QUERY, ALL, 3, modality="wiki", agent_name="wiki_search_agent"
        )
    assert sorted(
        (flat["page_type"], flat.get("origin", ""))
        for hit in wiki["results"]
        for flat in (_flatten_search_hit(hit),)
    ) == [("index", ""), ("session", "filed"), ("session", "filed")]

    with recorded_completion_lm(_port_answer(""), requests) as lm:
        with dspy.context(lm=lm):
            written = await dispatcher._cited_answer(
                TIDE_COMPARISON,
                wiki["results"],
                ALL,
                None,
                "",
                shipped_endpoint(SHIPPED_WRITER),
            )

    assert written == {"status": "unanswered", "missing": TIDE_COMPARISON}
    assert requests == []


ANSWERED_REPLY_KEYS = DOCUMENT_REPLY_KEYS | {"written"}
PORT_NOTES = [("document", "both_port_notes"), ("document", "both_heap_notes")]


def _asked(reply: dict) -> tuple:
    gateway = reply["gateway"]
    return (
        gateway["complexity"],
        gateway["steps_decision"],
        gateway["wants_decision"],
        gateway["routed_to"],
    )


async def test_a_question_is_answered_from_its_one_search_with_no_plan(
    stack, monkeypatch
):
    import dspy

    requests: list = []
    events: list = []
    remembered = _remembered_plans(monkeypatch)
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    notes = await _notes_alone(dispatcher, PORT_QUESTION, BOTH)
    assert _notes_ids(notes["results"]) == ["both_port_notes", "both_heap_notes"]
    dispatcher.searches.clear()

    with recorded_completion_lm(
        _lane_lm([], [_port_answer("")], events), requests
    ) as lm:
        with dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH)

    assert _asked(reply) == ("simple", "one", "answer", "document_agent")
    assert events == [("write",)]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert set(reply) == ANSWERED_REPLY_KEYS
    assert _tagged_ids(reply["results"]) == PORT_NOTES
    assert reply["results_count"] == 2
    assert reply["message"] == f"Found 2 results for '{PORT_QUESTION}'"
    assert [
        line.split(" - ")[0]
        for line in _section(requests[0]["messages"][-1]["content"], "items")
    ] == ["[1] document: Web Client Notes", "[2] document: Vespa Sizing Notes"]
    assert reply["written"] == {
        "status": "written",
        "text": "The web client's server listens on port 8090. [1]",
        "sentences": [
            {"text": "The web client's server listens on port 8090.", "cites": [1]}
        ],
        "sources": [PORT_SOURCE],
        "missing": "",
    }
    assert remembered == []


async def test_a_question_missing_a_piece_gets_a_search_and_sentences_with_no_plan(
    stack, monkeypatch
):
    import dspy

    requests: list = []
    events: list = []
    remembered = _remembered_plans(monkeypatch)
    heap = "The config server has a two gigabyte heap."
    answer = _lane_lm([], [_port_answer(), _added_answer((heap, (1,)))], events)
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    first = await _notes_alone(dispatcher, PORT_QUESTION, BOTH, 1)
    second = await _notes_alone(dispatcher, HEAP_MISSING, BOTH, 1)
    assert (_notes_ids(first["results"]), _notes_ids(second["results"])) == (
        ["both_port_notes"],
        ["both_heap_notes"],
    )
    dispatcher.searches.clear()

    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH, 1)

    assert events == [("write",), ("write",)]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 1)] * 2
    # The answer added to was written from the one note the request found.
    assert _section(requests[0]["messages"][-1]["content"], "items") == [
        FOUND_NOTES.split("\n")[0]
    ]
    assert requests[1]["messages"][1]["content"] == (
        f"[[ ## request ## ]]\n{PORT_QUESTION}\n\n"
        "[[ ## answer_so_far ## ]]\n"
        "The web client's server listens on port 8090.\n\n"
        f"[[ ## lacking ## ]]\n{HEAP_MISSING}\n\n"
        "[[ ## items ## ]]\n"
        f"[1] {FOUND_NOTES.split(chr(10))[1][4:]}\n\n"
        f"{ADDS_PROMPT_END}"
    )
    assert set(reply) == ANSWERED_REPLY_KEYS | {"plan"}
    assert reply["plan"] == {
        "status": "searched_again",
        "wants": "written",
        "searches": [HEAP_FOUND],
        "refused": [],
    }
    assert _tagged_ids(reply["results"]) == HEAP_THEN_PORT
    assert reply["written"] == {
        "status": "written",
        "text": f"The web client's server listens on port 8090. [2] {heap} [1]",
        "sentences": [
            {"text": "The web client's server listens on port 8090.", "cites": [2]},
            {"text": heap, "cites": [1]},
        ],
        "sources": [HEAP_SOURCE, {**PORT_SOURCE, "n": 2}],
        "missing": "",
    }
    assert remembered == [
        (
            PORT_QUESTION,
            BOTH,
            [("document", PORT_QUESTION, 1), ("document", HEAP_MISSING, 1)],
        )
    ]


async def test_what_a_question_is_missing_is_searched_where_the_router_sends_it_too(
    stack,
):
    """The notes were searched; the router reads the answer and what it is
    missing and sends it to the code."""
    import dspy

    starts = "The code starts it with serve_web_client."
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    code = await _code_alone(dispatcher, START_MISSING, BOTH, 1)
    assert _code_ids(code["results"]) == [WEB_SERVER]
    again = await _notes_alone(dispatcher, START_MISSING, BOTH, 1)
    assert _notes_ids(again["results"]) == ["both_port_notes"]
    dispatcher.searches.clear()
    answer = _lane_lm([], [_port_answer(START_MISSING), _added_answer((starts, (1,)))])
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        with collecting_degradations() as collected:
            reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH, 1)

    assert collected == []
    assert sorted(dispatcher.searches) == [
        (BOTH, "code", "code_search_agent", 1),
        (BOTH, "document", "document_agent", 1),
        (BOTH, "document", "document_agent", 1),
    ]
    assert reply["plan"] == {
        "status": "searched_again",
        "wants": "written",
        "searches": [
            {"query": START_MISSING, "source": "document", "results_count": 1},
            {"query": START_MISSING, "source": "code", "results_count": 1},
        ],
        "refused": [],
    }
    assert sorted(_tagged_ids(reply["results"])) == [
        ("code", WEB_SERVER),
        ("document", "both_port_notes"),
    ]
    assert [sentence["text"] for sentence in reply["written"]["sentences"]] == [
        PORT_ANSWER["sentences"][0]["text"],
        starts,
    ]
    cited = {
        source["n"]: (source["source"], source["id"])
        for source in reply["written"]["sources"]
    }
    assert [
        cited[n]
        for sentence in reply["written"]["sentences"]
        for n in sentence["cites"]
    ] == [
        ("document", "both_port_notes"),
        ("code", code["results"][0]["document_id"]),
    ]


async def test_what_a_code_question_is_missing_is_searched_in_the_notes_beside_it(
    stack,
):
    """The question went to the code with the notes beside it, and the router
    sends what its answer is missing to the code: the note that holds it is
    found all the same, and is what the writer adds from."""
    import dspy

    requests: list = []
    memory = "The content nodes keep the rest of the pod memory for attributes."
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    asked = ((START_QUESTION, "code"), (START_QUESTION, "document"))
    lacks = ((MEMORY_MISSING, "code"), (MEMORY_MISSING, "document"))
    first = await _most_similar_first(dispatcher, *asked)
    both = await _most_similar_first(dispatcher, *asked, *lacks)
    assert (first[0], both[0]) == (
        ("code", WEB_SERVER),
        ("document", "both_heap_notes"),
    )
    dispatcher.searches.clear()
    answer = _lane_lm(
        [],
        [
            _written_answer((STARTS_IT, (1,)), missing=MEMORY_MISSING),
            _added_answer((memory, (1,))),
        ],
    )
    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        with collecting_degradations() as collected:
            reply = await dispatcher._execute_gateway_task(START_QUESTION, {}, BOTH, 1)

    assert collected == []
    assert _asked(reply) == ("simple", "one", "answer", "code_search_agent")
    assert (
        sorted(dispatcher.searches)
        == [(BOTH, "code", "code_search_agent", 1)] * 2
        + [(BOTH, "document", "document_agent", 1)] * 2
    )
    assert reply["plan"] == {
        "status": "searched_again",
        "wants": "written",
        "searches": [
            {"query": MEMORY_MISSING, "source": "code", "results_count": 1},
            {"query": MEMORY_MISSING, "source": "document", "results_count": 1},
        ],
        "refused": [],
    }
    assert _section(requests[1]["messages"][-1]["content"], "items") == [
        f"[1] {FOUND_NOTES.split(chr(10))[1][4:]}"
    ]
    assert _tagged_ids(reply["results"]) == [
        ("document", "both_heap_notes"),
        ("code", WEB_SERVER),
    ]
    assert reply["written"]["sentences"] == [
        {"text": STARTS_IT, "cites": [2]},
        {"text": memory, "cites": [1]},
    ]


async def test_a_router_that_fails_for_what_is_missing_leaves_the_searched_sources(
    stack,
):
    """The router service answers the request and drops the question about
    what its answer is missing."""
    import dspy

    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    answer = _lane_lm([], [_port_answer(RESTART_MISSING), _added_answer(missing="")])
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        with collecting_degradations() as collected:
            reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH, 2)

    assert [entry.reason for entry in collected] == ["missing_source_unavailable"]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 2)] * 2
    assert reply["plan"] == {
        "status": "searched_again",
        "wants": "written",
        "searches": [
            {"query": RESTART_MISSING, "source": "document", "results_count": 2}
        ],
        "refused": [],
    }
    assert reply["written"]["sentences"] == PORT_ANSWER["sentences"]


async def test_a_description_of_items_calls_neither_the_writer_nor_the_planner(stack):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack)
    alone = await _notes_alone(dispatcher, BOUND_NOTES_QUERY, BOTH)

    with recorded_completion_lm(_port_answer(""), requests) as lm:
        with dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(BOUND_NOTES_QUERY, {}, BOTH)

    assert _asked(reply) == ("simple", "one", "items", "document_agent")
    assert requests == []
    assert set(reply) == DOCUMENT_REPLY_KEYS
    assert _notes_ids(reply["results"]) == _notes_ids(alone["results"])


async def test_a_question_the_writer_cannot_answer_keeps_its_hits_and_says_why(
    stack, caplog
):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(RECORDED_REFUSAL, requests) as lm:
        with dspy.context(lm=lm):
            with caplog.at_level(logging.WARNING, logger="cogniverse_runtime"):
                reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH)

    why = "the writer answered outside its schema"
    assert [_is_writer(request) for request in requests] == [True]
    assert set(reply) == ANSWERED_REPLY_KEYS
    assert reply["written"] == {"status": "unavailable", "reason": why}
    assert _tagged_ids(reply["results"]) == PORT_NOTES
    assert _answer_warnings(caplog) == [
        f"No written answer for tenant {BOTH}; replying with the hits: {why}"
    ]


async def test_a_planner_that_fails_for_what_is_missing_leaves_the_first_answer(
    stack, caplog, monkeypatch
):
    import dspy

    remembered = _remembered_plans(monkeypatch)
    events: list = []
    # Searched already, so the planner is asked for something else to search.
    answer = _lane_lm([RECORDED_REFUSAL], [_port_answer(PORT_QUESTION)], events)
    dispatcher = _dispatcher(stack, _RecordingDispatcher)

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        with caplog.at_level(logging.WARNING, logger="cogniverse_runtime"):
            reply = await dispatcher._execute_gateway_task(PORT_QUESTION, {}, BOTH)

    assert events == [("write",), ("plan",)]
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert set(reply) == ANSWERED_REPLY_KEYS
    assert reply["written"] == {
        "status": "written",
        "text": "The web client's server listens on port 8090. [1]",
        "sentences": [
            {"text": "The web client's server listens on port 8090.", "cites": [1]}
        ],
        "sources": [PORT_SOURCE],
        "missing": PORT_QUESTION,
    }
    assert _tagged_ids(reply["results"]) == PORT_NOTES
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No further search plan")
    ] == [
        f"No further search plan for tenant {BOTH}, searching again for "
        f"'{PORT_QUESTION}': the planner answered outside its schema"
    ]
    assert remembered == []


async def test_a_question_reads_the_saved_page_beside_its_search(stack):
    import dspy

    serviced = "The tide gauge is serviced every second Friday by the electrician."
    prompts: list = []

    def answer(request):
        user = request["messages"][-1]["content"]
        if _is_writer(request):
            prompts.append(user)
            return _written_answer((serviced, (1,)))
        # The wiki search's own query rewrite.
        return RECORDED_REFUSAL

    wiki = stack.wiki_managers(ALL)
    schema = f"{WIKI_SCHEMA}_{ALL.replace(':', '_')}"
    saved = wiki.save_session(
        query=TIDE_QUESTION,
        response=serviced,
        entities=[],
        agent_name="search_agent",
    )
    try:
        _wait_for_documents(stack.http_port, schema, len(ALL_PAGES) + 2)
        dispatcher = _dispatcher(stack)
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(TIDE_QUESTION, {}, ALL)
    finally:
        wiki.delete_page(saved.doc_id)
        _wait_for_documents(stack.http_port, schema, len(ALL_PAGES) + 1)

    title = f"Session — {TIDE_QUESTION}"
    assert _asked(reply) == ("simple", "one", "answer", "document_agent")
    assert [line.split(" - ")[0] for line in _section(prompts[0], "items")] == [
        f"[1] wiki: {title}",
        "[2] document: Harbour Office Notes",
    ]
    assert [
        (hit["source"], flat.get("page_type"), flat.get("origin"))
        for hit in reply["results"]
        for flat in (_flatten_search_hit(hit),)
    ] == [("wiki", "session", "saved"), ("document", None, None)]
    assert [
        (flat.get("page_type"), flat.get("origin"))
        for hit in reply["wiki"]["results"]
        for flat in (_flatten_search_hit(hit),)
    ] == [("session", "saved")]
    assert reply["written"] == {
        "status": "written",
        "text": f"{serviced} [1]",
        "sentences": [{"text": serviced, "cites": [1]}],
        "sources": [
            {
                "n": 1,
                "source": "wiki",
                "id": f"id:wiki_content:{schema}::{saved.doc_id}",
                "title": title,
            }
        ],
        "missing": "",
    }


async def test_concurrent_questions_each_get_an_answer_from_their_own_hits(stack):
    import dspy

    def answer(request):
        items = _section(request["messages"][-1]["content"], "items")
        return _written_answer((f"read {items[0].split(' - ')[0]}", (1,)))

    dispatcher = _dispatcher(stack)
    asked = [(PORT_QUESTION, BOTH), (TIDE_QUESTION, ALL)] * 3
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        replies = await asyncio.gather(
            *(
                dispatcher._execute_gateway_task(query, {}, tenant)
                for query, tenant in asked
            )
        )

    assert [
        (reply["written"]["text"], reply["written"]["sources"][0]["id"])
        for reply in replies
    ] == [
        ("read [1] document: Web Client Notes [1]", "both_port_notes"),
        ("read [1] document: Harbour Office Notes [1]", "all_tide_notes"),
    ] * 3


def _exactly_repeatable(reply: dict) -> tuple:
    """What two runs of one request share to the last digit: its fields, its
    hits in order and its answer. Scores and span ids belong to a run."""
    return (
        set(reply),
        _tagged_ids(reply["results"]),
        reply["message"],
        reply["written"],
        reply["answer"],
        reply["gateway"],
    )


async def test_a_streamed_question_shows_its_hits_before_the_writer_reads_them(stack):
    import dspy

    shown = threading.Event()
    writer_waited: list = []
    seen: list = []

    def answer(_request):
        writer_waited.append((shown.wait(10), list(seen)))
        return _port_answer("")

    unlearned = {"tenant_id": BOTH, "learn": False}
    dispatcher = _dispatcher(stack)
    events: list = []
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        async for event in dispatcher.dispatch_stream(
            "gateway_agent", PORT_QUESTION, unlearned
        ):
            events.append(event)
            if event.get("phase") in REPLY_PHASES or event["type"] == "final":
                seen.append(event.get("phase", "final"))
                shown.set()
        dispatched = await dispatcher.dispatch(
            "gateway_agent", PORT_QUESTION, unlearned
        )

    assert writer_waited[0] == (True, ["results"])
    assert seen == ["results", "answer_sentence", "final"]
    results, sentence = (e["data"] for e in events if e.get("phase") in REPLY_PHASES)
    reply = events[-1]["data"]
    assert (results["round"], results["replaces"]) == (1, None)
    assert _tagged_ids(results["reply"]["results"]) == PORT_NOTES
    assert results["reply"]["results"] == reply["results"]
    assert "written" not in results["reply"]
    assert sentence == {
        "round": 1,
        "index": 0,
        "sentence": {
            "text": "The web client's server listens on port 8090.",
            "cites": [1],
        },
        "sources": [PORT_SOURCE],
    }
    assert reply["written"]["sentences"] == [sentence["sentence"]]
    assert _exactly_repeatable(reply) == _exactly_repeatable(dispatched)


async def test_a_streamed_second_round_shows_its_hits_the_answer_and_what_it_adds(
    stack, monkeypatch
):
    import dspy

    _remembered_plans(monkeypatch)
    answer = _lane_lm(
        [], [_port_answer(), _added_answer(("The heap is two gigabytes.", (1,)))]
    )
    dispatcher = _dispatcher(stack)
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        events = [
            event
            async for event in stream_agent_events(
                dispatcher,
                "gateway_agent",
                PORT_QUESTION,
                BOTH,
                {"learn": False},
                "",
                1,
            )
        ]

    steps = [e for e in events if e.get("phase") in REPLY_PHASES]
    assert [
        (e["phase"], e["data"]["round"], e["data"].get("replaces")) for e in steps
    ] == [
        ("results", 1, None),
        ("answer_sentence", 1, None),
        ("searching_again", 2, None),
        ("results", 2, 1),
        ("answer_sentence", 2, None),
        ("answer_sentence", 2, None),
    ]
    reply = events[-1]["data"]
    assert steps[2]["data"]["missing"] == HEAP_MISSING
    assert reply["plan"] == {
        "status": "searched_again",
        "wants": "written",
        "searches": [HEAP_FOUND],
        "refused": [],
    }
    assert _tagged_ids(steps[3]["data"]["reply"]["results"]) == HEAP_THEN_PORT
    assert steps[3]["data"]["reply"]["results"] == reply["results"]
    heap_source, port_source = reply["written"]["sources"]
    assert (heap_source, port_source) == (HEAP_SOURCE, {**PORT_SOURCE, "n": 2})
    assert [
        (step["data"]["index"], step["data"]["sentence"], step["data"]["sources"])
        for step in steps[4:]
    ] == [
        (
            0,
            {"text": "The web client's server listens on port 8090.", "cites": [2]},
            [port_source],
        ),
        (1, {"text": "The heap is two gigabytes.", "cites": [1]}, [heap_source]),
    ]
    assert reply["written"]["sentences"] == [
        step["data"]["sentence"] for step in steps[4:]
    ]


@pytest.mark.parametrize("query", [PORT_QUESTION, PORT_COMPARISON])
async def test_a_request_that_wants_no_answer_gets_the_hits_and_calls_no_model(
    stack, query
):
    import dspy

    requests: list = []
    dispatcher = _dispatcher(stack, _RecordingDispatcher)
    alone = await _notes_alone(dispatcher, query, BOTH)
    dispatcher.searches.clear()
    with recorded_completion_lm(_port_answer(""), requests) as lm:
        with dspy.context(lm=lm):
            reply = await dispatcher._execute_gateway_task(
                query, {"answer": "never"}, BOTH
            )

    assert requests == []
    assert dispatcher.searches == [(BOTH, "document", "document_agent", 10)]
    assert set(reply) == DOCUMENT_REPLY_KEYS
    assert _notes_ids(reply["results"]) == _notes_ids(alone["results"])


async def test_a_request_that_always_wants_an_answer_gets_one_for_a_list_of_items(
    stack,
):
    import dspy

    dispatcher = _dispatcher(stack)
    with recorded_completion_lm(_port_answer("")) as lm, dspy.context(lm=lm):
        reply = await dispatcher._execute_gateway_task(
            BOUND_NOTES_QUERY, {"answer": "always"}, BOTH
        )

    assert _asked(reply) == ("simple", "one", "items", "document_agent")
    assert set(reply) == ANSWERED_REPLY_KEYS
    assert reply["written"]["sentences"] == [
        {"text": "The web client's server listens on port 8090.", "cites": [1]}
    ]
