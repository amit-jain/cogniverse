"""A query that runs out of its time budget is answered as such, once, and
does not stop search for anyone else.

Real Vespa, reached through a recording proxy so every query that reaches it
is counted. Both tenants search the shipped video schema. This module's copy
of the schema folder gives ``bm25_only`` a 1 ms budget, which Vespa answers
with its timeout (HTTP 504, only error code 12), and leaves
``bm25_no_description`` at the shipped 2 s. Vespa's other timeout answer, HTTP
200 with the hits ranked before a heavy ranking ran out of time, needs a
corpus far larger than a test feeds; the proxy replays the one recorded from
the cluster (SOFT_TIMEOUT_ANSWER).

The document agent builds its own queries of the slow tenant's two documents,
stored as pages and as text. The same folder gives ``phased`` of the pages
schema the 1 ms budget; the shipped folder declares 5 s. No model is served
where this module runs, so the agent's query encoders are fixed-token
stand-ins (_FixedToken); Vespa is real.

The wiki lists the slow tenant's two pages with a query that names no rank
profile, on the budget the wiki manager gives it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import shutil
import socket
import threading
import time
import uuid
from pathlib import Path

import httpr
import numpy as np
import pytest
import requests
from vespa.exceptions import VespaError

import cogniverse_vespa.search_backend as search_backend_module
from cogniverse_agents.document_agent import (
    DocumentAgent,
    DocumentAgentDeps,
    DocumentSearchInput,
)
from cogniverse_agents.search.service import SearchService
from cogniverse_agents.search.vespa_query import (
    vespa_search_post,
)
from cogniverse_agents.wiki.wiki_manager import WikiManager
from cogniverse_core.agents.base import AgentConfigurationError
from cogniverse_core.common.models.model_loaders import OMNI_EMBED_SERVICE
from cogniverse_core.common.utils.circuit_breaker import CircuitOpenError
from cogniverse_core.query.encoders import QueryEncoder
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_vespa.ranking_strategy_extractor import (
    RankProfileNotDeclaredError,
    rank_profile_timeout_s,
)
from cogniverse_vespa.search_timeout import SearchTimedOut
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.omni_stand_in import serve_omni, sign_bits, unit_vector
from tests.utils.vespa_test_helpers import (
    NON_IDEAL_STATE_ANSWER,
    SOFT_TIMEOUT_ANSWER,
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
    schema_tensor_dim,
    schemas_with_budgets,
    serve_search_route,
)

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

CONFIG = json.loads(Path("configs/config.json").read_text())
BASE_SCHEMA = "video_embeddinggemma2_sv_chunk_30s"
PROFILE = "timeout_chunks"
RUN = uuid.uuid4().hex[:8]
SLOW_TENANT = f"tmo{RUN}:slow"
OTHER_TENANT = f"tmo{RUN}:other"
SLOW_SCHEMA = schema_full_name(BASE_SCHEMA, SLOW_TENANT)
OTHER_SCHEMA = schema_full_name(BASE_SCHEMA, OTHER_TENANT)
QUERY = "red kayak river"
OUT_OF_TIME = "bm25_only"
IN_TIME = "binary_binary"
BUDGET_S = 0.001
# The query encodes to the spoken clip's vector, 200 sign bits away from the
# described clip's.
SEGMENTS = {
    "clip_spoken": {
        "video_title": "clip two",
        "segment_description": "a person talks to the camera",
        "audio_transcript": "we paddled the red kayak down the river",
        "embedding_binary": {"values": sign_bits(unit_vector([]))},
    },
    "clip_described": {
        "video_title": "clip one",
        "segment_description": "a red kayak drifts down the river",
        "audio_transcript": "hello there",
        "embedding_binary": {"values": sign_bits(unit_vector(slice(0, 200)))},
    },
}
OTHER_RANKING = ["clip_spoken", "clip_described"]
TIMED_OUT_BODY = {
    "error": "search_timed_out",
    "message": "Ranking 'bm25_only' ran out of its 0.001 s budget for this query.",
    "failure": "SearchTimedOut",
    "profile": PROFILE,
    "strategy": OUT_OF_TIME,
    "timeout_s": BUDGET_S,
}
BREAKER_RESET_S = 15.0
PAGES_SCHEMA = "document_pplx_page_mv"
PAGES_PROFILE = "document_pplx_page_mv"
PAGES_TENANT_SCHEMA = schema_full_name(PAGES_SCHEMA, SLOW_TENANT)
PAGES_RANKING = "default"
PAGE_QUERY = "quarterly revenue chart"
PAGE_BYTES = schema_tensor_dim(PAGES_SCHEMA, "embedding_binary")
PAGE_DIM = PAGE_BYTES * 8
PAGE_RANKINGS = [
    profile["name"]
    for profile in json.loads(
        Path(f"configs/schemas/{PAGES_SCHEMA}_schema.json").read_text()
    )["rank_profiles"]
]
TEXT_SCHEMA = "document_text"
TEXT_PROFILE = "document_text_semantic"
TEXT_TENANT_SCHEMA = schema_full_name(TEXT_SCHEMA, SLOW_TENANT)
TEXT_RANKING = "hybrid_float_bm25"
TEXT_DIM = schema_tensor_dim(TEXT_SCHEMA, "embedding")
# "chart" sends a search to the pages alone; without it both stores are
# searched.
BOTH_QUERY = "quarterly revenue"
# Each document is one page of one band and one text window of one token. The
# chart's is the one every query encodes to, the cover's its opposite, so every
# ranking that reads an embedding puts the chart first.
PAGES = {
    "revenue_chart": {
        "document_title": "Quarterly Revenue Chart",
        "embedding_binary": {"blocks": {"0": [-1] * PAGE_BYTES}},
    },
    "blank_cover": {
        "document_title": "Empty Cover Page",
        "embedding_binary": {"blocks": {"0": [0] * PAGE_BYTES}},
    },
}
TEXTS = {
    "revenue_chart": {
        "document_title": "Quarterly Revenue Chart",
        "full_text": "quarterly revenue grew in every region",
        "embedding": {"blocks": {"0": [0.1] * TEXT_DIM}},
    },
    "blank_cover": {
        "document_title": "Empty Cover Page",
        "full_text": "cover of the quarterly report",
        "embedding": {"blocks": {"0": [-0.1] * TEXT_DIM}},
    },
}
DOCUMENTS_RANKED = ["revenue_chart", "blank_cover"]
WIKI_SCHEMA = "wiki_pages"
WIKI_TENANT_SCHEMA = schema_full_name(WIKI_SCHEMA, SLOW_TENANT)
WIKI_PAGES = {
    "wiki_session_paddling": {
        "page_type": "session",
        "title": "Session — where to paddle",
        "slug": "session_paddling",
        "content": "Asked where to paddle; the river was suggested.",
    },
    "wiki_topic_kayaks": {
        "page_type": "topic",
        "title": "Kayaks",
        "slug": "kayaks",
        "content": "A kayak is a narrow boat moved with a double-bladed paddle.",
    },
}


@pytest.fixture(autouse=True)
def _telemetry_disabled():
    """The search route opens spans; keep them off any collector."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if telemetry_manager_module._telemetry_manager is installed:
        telemetry_manager_module._telemetry_manager = None


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _schemas_with_short_budget(root: Path) -> Path:
    """The shipped schema folder with ``bm25_only`` of the video schema and
    ``default`` of the pages schema given a 1 ms budget."""
    return schemas_with_budgets(
        root,
        {
            BASE_SCHEMA: {OUT_OF_TIME: BUDGET_S},
            PAGES_SCHEMA: {PAGES_RANKING: BUDGET_S},
        },
    )


def _routed_config_manager(shared_vespa, port: int, encoder_url: str):
    """Profiles stored in the real Vespa; searches sent to ``port`` and query
    encodes to ``encoder_url``."""
    config_manager = make_config_manager(
        shared_vespa, inference_service_urls={OMNI_EMBED_SERVICE: encoder_url}
    )
    config_manager.set_system_config(
        dataclasses.replace(
            config_manager.get_system_config(),
            backend_url="http://127.0.0.1",
            backend_port=port,
        )
    )
    for tenant in (SLOW_TENANT, OTHER_TENANT):
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(
                PROFILE, CONFIG["backend"]["profiles"][BASE_SCHEMA]
            ),
            tenant_id=tenant,
        )
    return config_manager


@pytest.fixture(scope="module")
def stack(shared_vespa, tmp_path_factory):
    BackendRegistry.clear_instances()
    search_backend_module._RANKING_STRATEGIES_CACHE = None
    schemas = _schemas_with_short_budget(tmp_path_factory.mktemp("timeouts"))
    vespa_url = f"http://localhost:{shared_vespa['http_port']}"
    with (
        InterceptFaultProxy(vespa_url) as proxy,
        serve_omni({QUERY: unit_vector([])}.get) as encoder_url,
    ):
        config_manager = _routed_config_manager(shared_vespa, proxy.port, encoder_url)
        for tenant in (SLOW_TENANT, OTHER_TENANT):
            schema = deploy_tenant_schema(
                shared_vespa,
                tenant_id=tenant,
                base_schema_name=BASE_SCHEMA,
                config_manager=config_manager,
            )
            for video_id, fields in SEGMENTS.items():
                response = requests.post(
                    f"{vespa_url}/document/v1/content/{schema}/docid/{video_id}_seg_0",
                    json={"fields": {"video_id": video_id, "segment_id": 0, **fields}},
                    timeout=30,
                )
                assert response.status_code == 200, response.text
        for base_schema, documents in ((PAGES_SCHEMA, PAGES), (TEXT_SCHEMA, TEXTS)):
            schema = deploy_tenant_schema(
                shared_vespa,
                tenant_id=SLOW_TENANT,
                base_schema_name=base_schema,
                config_manager=config_manager,
            )
            for document_id, fields in documents.items():
                response = requests.post(
                    f"{vespa_url}/document/v1/content/{schema}/docid/{document_id}",
                    json={"fields": {"document_id": document_id, **fields}},
                    timeout=30,
                )
                assert response.status_code == 200, response.text
        schema = deploy_tenant_schema(
            shared_vespa,
            tenant_id=SLOW_TENANT,
            base_schema_name=WIKI_SCHEMA,
            config_manager=config_manager,
        )
        for doc_id, fields in WIKI_PAGES.items():
            response = requests.post(
                f"{vespa_url}/document/v1/content/{schema}/docid/{doc_id}",
                json={"fields": {"doc_id": doc_id, "tenant_id": SLOW_TENANT, **fields}},
                timeout=30,
            )
            assert response.status_code == 200, response.text
        loader = FilesystemSchemaLoader(schemas)
        with serve_search_route(
            config_manager, tenants=[SLOW_TENANT, OTHER_TENANT], schemas_dir=schemas
        ) as url:
            yield {
                "proxy": proxy,
                "url": url,
                "schemas": schemas,
                "service": SearchService(CONFIG, config_manager, loader),
                "shared_vespa": shared_vespa,
                "encoder_url": encoder_url,
                "config_manager": config_manager,
                "loader": loader,
            }
    BackendRegistry.clear_instances()
    search_backend_module._RANKING_STRATEGIES_CACHE = None


def _query_bodies(proxy: InterceptFaultProxy, schema: str) -> list[dict]:
    """The body of each query on ``schema`` that reached the proxy, in order."""
    with proxy._lock:
        seen = list(proxy.requests)
    bodies = [
        json.loads(body or b"{}")
        for method, path, body in seen
        if method == "POST" and path.startswith("/search/")
    ]
    return [body for body in bodies if f" from {schema} " in body.get("yql", "")]


def _queries_reaching(proxy: InterceptFaultProxy, schema: str) -> int:
    return len(_query_bodies(proxy, schema))


def _searches_reaching(proxy: InterceptFaultProxy) -> int:
    """Every query that reached the proxy, whatever it searched."""
    with proxy._lock:
        seen = list(proxy.requests)
    return sum(
        1
        for method, path, _ in seen
        if method == "POST" and path.startswith("/search/")
    )


def _search(stack, tenant: str, strategy: str):
    return stack["service"].search(
        QUERY, PROFILE, tenant, top_k=10, ranking_strategy=strategy
    )


def _route(url: str, tenant: str, strategy: str) -> requests.Response:
    return requests.post(
        f"{url}/search/",
        json={
            "query": QUERY,
            "profile": PROFILE,
            "strategy": strategy,
            "tenant_id": tenant,
            "top_k": 10,
        },
        timeout=60,
    )


def _source_ids(results) -> list[str]:
    return [r.document.metadata["source_id"] for r in results]


def test_a_query_out_of_time_raises_once_naming_its_ranking_and_budget(stack, caplog):
    proxy = stack["proxy"]
    before = _queries_reaching(proxy, SLOW_SCHEMA)
    with caplog.at_level(logging.ERROR, logger="cogniverse_vespa.search_backend"):
        with pytest.raises(SearchTimedOut) as raised:
            _search(stack, SLOW_TENANT, OUT_OF_TIME)
    timed_out = raised.value

    assert (timed_out.schema, timed_out.ranking, timed_out.timeout_s) == (
        SLOW_SCHEMA,
        OUT_OF_TIME,
        BUDGET_S,
    )
    assert uuid.UUID(timed_out.correlation_id).version == 4
    assert str(timed_out) == (
        f"[{timed_out.correlation_id}] Query on {SLOW_SCHEMA} ranked by "
        f"'{OUT_OF_TIME}' ran out of its 0.001 s budget"
    )
    assert [
        r.getMessage()
        for r in caplog.records
        if r.name == "cogniverse_vespa.search_backend"
    ] == [f"[{timed_out.correlation_id}] Search failed: {timed_out}"]
    assert _queries_reaching(proxy, SLOW_SCHEMA) - before == 1


def test_timed_out_queries_leave_the_other_tenant_served(stack):
    for _ in range(6):
        with pytest.raises(SearchTimedOut):
            _search(stack, SLOW_TENANT, OUT_OF_TIME)

    results = _search(stack, OTHER_TENANT, IN_TIME)

    assert _source_ids(results) == OTHER_RANKING
    assert results.ranking_strategy == IN_TIME


def test_the_route_answers_a_timed_out_query_with_504(stack):
    response = _route(stack["url"], SLOW_TENANT, OUT_OF_TIME)

    assert response.status_code == 504, response.text
    assert response.json() == {"detail": TIMED_OUT_BODY}
    assert "Retry-After" not in response.headers


def test_concurrent_timeouts_and_searches_each_get_their_own_answer(stack):
    barrier = threading.Barrier(16)
    answers: dict[tuple[str, int], requests.Response] = {}
    lock = threading.Lock()

    def ask(tenant: str, strategy: str, n: int) -> None:
        barrier.wait(timeout=30)
        response = _route(stack["url"], tenant, strategy)
        with lock:
            answers[(tenant, n)] = response

    threads = [
        threading.Thread(target=ask, args=(tenant, strategy, n))
        for n in range(8)
        for tenant, strategy in ((SLOW_TENANT, OUT_OF_TIME), (OTHER_TENANT, IN_TIME))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert len(answers) == 16
    for n in range(8):
        slow, other = answers[(SLOW_TENANT, n)], answers[(OTHER_TENANT, n)]
        assert (slow.status_code, slow.json()) == (504, {"detail": TIMED_OUT_BODY})
        assert other.status_code == 200, other.text
        assert [r["source_id"] for r in other.json()["results"]] == OTHER_RANKING
    after = _route(stack["url"], OTHER_TENANT, IN_TIME)
    assert [r["source_id"] for r in after.json()["results"]] == OTHER_RANKING


def test_the_agent_path_raises_a_timed_out_query_once(stack):
    proxy = stack["proxy"]
    before = _queries_reaching(proxy, SLOW_SCHEMA)

    with pytest.raises(SearchTimedOut) as raised:
        vespa_search_post(
            proxy.url,
            {
                "yql": f"select * from {SLOW_SCHEMA} where true",
                "hits": 3,
                "model.restrict": SLOW_SCHEMA,
                "ranking.profile": OUT_OF_TIME,
            },
            timeout_s=BUDGET_S,
            correlation_id="image_search_agent:slow",
        )

    timed_out = raised.value
    assert (
        timed_out.schema,
        timed_out.ranking,
        timed_out.timeout_s,
        timed_out.correlation_id,
    ) == (SLOW_SCHEMA, OUT_OF_TIME, BUDGET_S, "image_search_agent:slow")
    assert _queries_reaching(proxy, SLOW_SCHEMA) - before == 1


class _FixedToken(QueryEncoder):
    """Encodes every query as the chart's one token, ``dim`` wide."""

    def __init__(self, dim: int):
        self._dim = dim

    def encode(self, query: str) -> np.ndarray:
        return np.full((1, self._dim), 0.1, dtype=np.float32)

    def get_embedding_dim(self) -> int:
        return self._dim


def _document_agent(stack, schema_loader, rankings: dict[str, str]) -> DocumentAgent:
    """A document agent given what the dispatcher gives it for a tenant with
    the schemas of ``rankings`` deployed, searching the slow tenant through
    the proxy. Each schema's profile defaults to the ranking named for it."""
    profiles = {PAGES_SCHEMA: PAGES_PROFILE, TEXT_SCHEMA: TEXT_PROFILE}
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile=TEXT_PROFILE,
            visual_profile=PAGES_PROFILE,
            vespa_endpoint=stack["proxy"].url,
            tenant_id=SLOW_TENANT,
            encoder_config={
                "backend": {
                    "profiles": {
                        profile: {
                            "schema_name": schema,
                            **(
                                {"default_ranking": rankings[schema]}
                                if schema in rankings
                                else {}
                            ),
                        }
                        for schema, profile in profiles.items()
                    }
                }
            },
            deployed_document_schemas=tuple(rankings),
            schema_loader=schema_loader,
        )
    )
    agent._query_encoder = _FixedToken(PAGE_DIM)
    agent._text_query_encoder = _FixedToken(TEXT_DIM)
    return agent


def _page_agent(stack, schema_loader, ranking: str = PAGES_RANKING) -> DocumentAgent:
    """A document agent for a tenant with pages only, ranked by ``ranking``."""
    return _document_agent(stack, schema_loader, {PAGES_SCHEMA: ranking})


async def _found(agent: DocumentAgent, query: str) -> list[tuple[str, str]]:
    """The documents ``agent`` finds for ``query`` and the strategy that found
    each, asked as the dispatcher asks it."""
    output = await agent.process(
        DocumentSearchInput(query=query, limit=5, tenant_id=SLOW_TENANT)
    )
    return [(found.document_id, found.strategy_used) for found in output.results]


async def _page_ids(agent: DocumentAgent) -> list[str]:
    """The pages ``agent`` finds for the page query."""
    return [document_id for document_id, _ in await _found(agent, PAGE_QUERY)]


async def test_an_agent_query_out_of_time_raises_once_naming_its_ranking_and_budget(
    stack,
):
    proxy = stack["proxy"]
    agent = _page_agent(stack, FilesystemSchemaLoader(stack["schemas"]))
    before = _queries_reaching(proxy, PAGES_TENANT_SCHEMA)

    with pytest.raises(SearchTimedOut) as raised:
        await _page_ids(agent)

    timed_out = raised.value
    assert (
        timed_out.schema,
        timed_out.ranking,
        timed_out.timeout_s,
        timed_out.correlation_id,
    ) == (
        PAGES_TENANT_SCHEMA,
        PAGES_RANKING,
        BUDGET_S,
        f"document_agent:{SLOW_TENANT}",
    )
    assert _queries_reaching(proxy, PAGES_TENANT_SCHEMA) - before == 1


async def test_an_agent_query_carries_the_budget_its_schema_declares(stack):
    proxy = stack["proxy"]
    agent = _page_agent(stack, FilesystemSchemaLoader(Path("configs/schemas")))
    before = _queries_reaching(proxy, PAGES_TENANT_SCHEMA)

    found = await _found(agent, PAGE_QUERY)

    assert found == [("revenue_chart", "visual"), ("blank_cover", "visual")]
    [body] = _query_bodies(proxy, PAGES_TENANT_SCHEMA)[before:]
    assert (body["model.restrict"], body["ranking.profile"], body["timeout"]) == (
        PAGES_TENANT_SCHEMA,
        PAGES_RANKING,
        "2.0s",
    )
    assert sorted(body) == [
        "grouping.globalMaxGroups",
        "hits",
        "input.query(qtb)",
        "model.restrict",
        "ranking.profile",
        "timeout",
        "yql",
    ]


async def test_a_search_of_pages_and_text_gives_each_query_its_own_schemas_budget(
    stack, tmp_path
):
    """Each schema declares two rankings, each at a budget no other holds, so
    a query on the other schema's budget or the other ranking's would show."""
    proxy = stack["proxy"]
    schemas = schemas_with_budgets(
        tmp_path,
        {
            PAGES_SCHEMA: {PAGES_RANKING: 3.5, "bm25_only": 4.5},
            TEXT_SCHEMA: {PAGES_RANKING: 2.5, TEXT_RANKING: 1.5},
        },
    )
    agent = _document_agent(
        stack,
        FilesystemSchemaLoader(schemas),
        {PAGES_SCHEMA: PAGES_RANKING, TEXT_SCHEMA: TEXT_RANKING},
    )
    before = {
        schema: _queries_reaching(proxy, schema)
        for schema in (PAGES_TENANT_SCHEMA, TEXT_TENANT_SCHEMA)
    }

    found = await _found(agent, BOTH_QUERY)

    assert found == [("revenue_chart", "hybrid"), ("blank_cover", "hybrid")]
    assert {
        schema: [
            (body["ranking.profile"], body["timeout"])
            for body in _query_bodies(proxy, schema)[sent:]
        ]
        for schema, sent in before.items()
    } == {
        PAGES_TENANT_SCHEMA: [(PAGES_RANKING, "3.5s")],
        TEXT_TENANT_SCHEMA: [(TEXT_RANKING, "1.5s")],
    }


def test_concurrent_agent_searches_each_carry_their_own_rankings_budget(
    stack, tmp_path
):
    """Searches released together, one per rank profile of the pages
    schema, through the one schema loader a dispatcher shares between its
    agents: each query reaches Vespa on its own ranking's budget."""
    proxy = stack["proxy"]
    budgets = {ranking: 3.0 + n / 4 for n, ranking in enumerate(PAGE_RANKINGS)}
    loader = FilesystemSchemaLoader(
        schemas_with_budgets(tmp_path, {PAGES_SCHEMA: budgets})
    )
    agents = {ranking: _page_agent(stack, loader, ranking) for ranking in budgets}
    barrier = threading.Barrier(len(agents))
    found: dict[str, list[str]] = {}
    lock = threading.Lock()
    before = _queries_reaching(proxy, PAGES_TENANT_SCHEMA)

    def search(ranking: str) -> None:
        barrier.wait(timeout=30)
        page_ids = asyncio.run(_page_ids(agents[ranking]))
        with lock:
            found[ranking] = page_ids

    threads = [threading.Thread(target=search, args=(ranking,)) for ranking in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    # bm25_only scores the title against a query this search does not send,
    # so both pages tie and order by id.
    assert found == {
        ranking: sorted(PAGES) if ranking == "bm25_only" else DOCUMENTS_RANKED
        for ranking in budgets
    }
    assert sorted(
        (body["ranking.profile"], body["timeout"])
        for body in _query_bodies(proxy, PAGES_TENANT_SCHEMA)[before:]
    ) == sorted((ranking, f"{budget_s}s") for ranking, budget_s in budgets.items())


async def _refused_unsent(stack, schema_loader) -> tuple[type, str]:
    """The error a page search through ``schema_loader`` raises, after
    checking that no query reached Vespa."""
    proxy = stack["proxy"]
    agent = _page_agent(stack, schema_loader)
    before = _searches_reaching(proxy)

    with pytest.raises(Exception) as refused:
        await _page_ids(agent)

    assert _searches_reaching(proxy) - before == 0
    return type(refused.value), str(refused.value)


async def test_a_schema_folder_without_the_schema_refuses_the_search_unsent(
    stack, tmp_path
):
    for name in ("document_text", "image_embeddinggemma2_sv"):
        shutil.copy(f"configs/schemas/{name}_schema.json", tmp_path)

    refused = await _refused_unsent(stack, FilesystemSchemaLoader(tmp_path))

    assert refused == (
        RankProfileNotDeclaredError,
        f"Schema '{PAGES_SCHEMA}' is not declared in {tmp_path}, so ranking "
        f"'{PAGES_RANKING}' has no time budget. Declared schemas: ['document_text', "
        "'image_embeddinggemma2_sv']",
    )


async def test_a_schema_without_the_ranking_refuses_the_search_unsent(stack, tmp_path):
    schema = json.loads(Path(f"configs/schemas/{PAGES_SCHEMA}_schema.json").read_text())
    schema["rank_profiles"] = [
        profile
        for profile in schema["rank_profiles"]
        if profile["name"] != PAGES_RANKING
    ]
    (tmp_path / f"{PAGES_SCHEMA}_schema.json").write_text(json.dumps(schema))

    refused = await _refused_unsent(stack, FilesystemSchemaLoader(tmp_path))

    assert refused == (
        RankProfileNotDeclaredError,
        f"Schema '{PAGES_SCHEMA}' declares no rank profile '{PAGES_RANKING}', so "
        "it has no time budget. Declared rank profiles: ['bm25_only', "
        "'binary_binary', 'float_binary']",
    )


async def test_an_agent_without_a_schema_folder_refuses_the_search_unsent(stack):
    refused = await _refused_unsent(stack, None)

    assert refused == (
        AgentConfigurationError,
        f"The time budget of ranking '{PAGES_RANKING}' of schema '{PAGES_SCHEMA}' "
        "is read from the schema folder of a FilesystemSchemaLoader; the agent's "
        "schema_loader is a NoneType",
    )


def test_the_wiki_lists_a_tenants_pages_on_its_own_budget(stack):
    proxy = stack["proxy"]

    def backend():
        return BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id=SLOW_TENANT,
            config={
                "backend": {
                    "url": "http://127.0.0.1",
                    "port": proxy.port,
                    "config_port": stack["shared_vespa"]["config_port"],
                }
            },
            config_manager=stack["config_manager"],
            schema_loader=stack["loader"],
        )

    wiki = WikiManager(
        backend_resolver=backend, tenant_id=SLOW_TENANT, schema_name=WIKI_TENANT_SCHEMA
    )
    sent = _queries_reaching(proxy, WIKI_TENANT_SCHEMA)

    pages = wiki._list_pages()

    assert sorted((p["doc_id"], p["page_type"], p["title"]) for p in pages) == [
        ("wiki_session_paddling", "session", "Session — where to paddle"),
        ("wiki_topic_kayaks", "topic", "Kayaks"),
    ]
    [body] = _query_bodies(proxy, WIKI_TENANT_SCHEMA)[sent:]
    assert body == {
        "yql": (
            f"select * from {WIKI_TENANT_SCHEMA} "
            f'where tenant_id contains "{SLOW_TENANT}" order by doc_id'
        ),
        "hits": 500,
        "offset": 0,
        "maxHits": 500,
        "maxOffset": 500,
        "ranking": "unranked",
        "model.restrict": WIKI_TENANT_SCHEMA,
        "timeout": "10.0s",
    }


@pytest.fixture
def ranking_out_of_time(stack):
    """Every query on the slow tenant's schema answered with Vespa's partial
    answer for a ranking that ran out of time."""
    proxy = stack["proxy"]

    def partial(method, path, body):
        if method != "POST" or not path.startswith("/search/"):
            return None
        if f" from {SLOW_SCHEMA} " not in json.loads(body or b"{}").get("yql", ""):
            return None
        return 200, SOFT_TIMEOUT_ANSWER

    proxy.intercept = partial
    yield proxy
    proxy.intercept = None


def test_a_partial_answer_out_of_time_raises_once_and_leaves_others_served(
    stack, ranking_out_of_time
):
    proxy = ranking_out_of_time
    before = _queries_reaching(proxy, SLOW_SCHEMA)
    raised = []
    for _ in range(6):
        with pytest.raises(SearchTimedOut) as timed_out:
            _search(stack, SLOW_TENANT, IN_TIME)
        raised.append(timed_out.value)

    assert [(e.schema, e.ranking, e.timeout_s) for e in raised] == [
        (SLOW_SCHEMA, IN_TIME, 2.0)
    ] * 6
    assert _queries_reaching(proxy, SLOW_SCHEMA) - before == 6
    assert _source_ids(_search(stack, OTHER_TENANT, IN_TIME)) == OTHER_RANKING
    response = _route(stack["url"], SLOW_TENANT, IN_TIME)
    assert (response.status_code, response.json()) == (
        504,
        {
            "detail": {
                "error": "search_timed_out",
                "message": (
                    f"Ranking '{IN_TIME}' ran out of its 2 s budget for this query."
                ),
                "failure": "SearchTimedOut",
                "profile": PROFILE,
                "strategy": IN_TIME,
                "timeout_s": 2.0,
            }
        },
    )


def test_the_agent_path_raises_a_partial_answer_out_of_time_once(
    stack, ranking_out_of_time
):
    proxy = ranking_out_of_time
    before = _queries_reaching(proxy, SLOW_SCHEMA)

    with pytest.raises(SearchTimedOut) as raised:
        vespa_search_post(
            proxy.url,
            {
                "yql": f"select * from {SLOW_SCHEMA} where true",
                "hits": 3,
                "model.restrict": SLOW_SCHEMA,
                "ranking.profile": IN_TIME,
            },
            timeout_s=rank_profile_timeout_s(stack["schemas"], BASE_SCHEMA, IN_TIME),
            correlation_id="image_search_agent:slow",
        )

    timed_out = raised.value
    assert (
        timed_out.schema,
        timed_out.ranking,
        timed_out.timeout_s,
        timed_out.correlation_id,
    ) == (SLOW_SCHEMA, IN_TIME, 2.0, "image_search_agent:slow")
    assert _queries_reaching(proxy, SLOW_SCHEMA) - before == 1


@pytest.fixture
def dead_endpoint(stack):
    """Searches sent to a closed port; the stored system config, which every
    config manager on this Vespa reads, is put back afterwards."""
    config_manager = _routed_config_manager(
        stack["shared_vespa"], _closed_port(), stack["encoder_url"]
    )
    stack_config = dataclasses.replace(
        config_manager.get_system_config(), backend_port=stack["proxy"].port
    )
    yield config_manager
    config_manager.set_system_config(stack_config)


def test_a_down_endpoint_opens_the_breaker_and_the_route_names_the_wait(
    stack, dead_endpoint
):
    config_manager = dead_endpoint
    service = SearchService(
        CONFIG, config_manager, FilesystemSchemaLoader(stack["schemas"])
    )
    for attempt in range(5):
        if attempt == 4:
            # The fifth failure opens the breaker before this call returns.
            opening_from = time.monotonic()
        with pytest.raises(httpr.ConnectError):
            service.search(QUERY, PROFILE, OTHER_TENANT, ranking_strategy=IN_TIME)
    opening_to = time.monotonic()

    started = time.monotonic()
    with pytest.raises(CircuitOpenError) as raised:
        service.search(QUERY, PROFILE, OTHER_TENANT, ranking_strategy=IN_TIME)
    finished = time.monotonic()
    assert finished - started < 0.05
    assert (
        BREAKER_RESET_S - (finished - opening_from)
        <= raised.value.retry_after_s
        <= BREAKER_RESET_S - (started - opening_to)
    )

    with serve_search_route(
        config_manager, tenants=[OTHER_TENANT], schemas_dir=stack["schemas"]
    ) as url:
        asked = time.monotonic()
        response = _route(url, OTHER_TENANT, IN_TIME)
        answered = time.monotonic()
    waits = range(
        math.ceil(BREAKER_RESET_S - (answered - opening_from)),
        math.ceil(BREAKER_RESET_S - (asked - opening_to)) + 1,
    )
    assert response.status_code == 503, response.text
    retry_after = int(response.headers["Retry-After"])
    assert retry_after in waits
    assert response.json() == {
        "detail": {
            "error": "search_unavailable",
            "message": (
                "The search backend failed repeatedly and is not being called; "
                f"retry after {retry_after}s."
            ),
            "failure": "CircuitOpenError",
            "profile": PROFILE,
            "strategy": IN_TIME,
            "retry_after_s": retry_after,
        }
    }


def test_degraded_answers_open_the_breaker_and_one_trial_closes_it(stack):
    """Vespa's answer while its content node is outside its ideal state is an
    endpoint fault: counted, so five of them open the breaker; once Vespa
    answers whole again the first search after the reset window closes it."""
    proxy = stack["proxy"]

    def degrade(method, path, body):
        if method != "POST" or not path.startswith("/search/"):
            return None
        if f" from {OTHER_SCHEMA} " not in json.loads(body or b"{}").get("yql", ""):
            return None
        return 200, NON_IDEAL_STATE_ANSWER

    proxy.intercept = degrade
    try:
        for _ in range(5):
            with pytest.raises(VespaError):
                _search(stack, OTHER_TENANT, IN_TIME)
        reached = (
            _queries_reaching(proxy, OTHER_SCHEMA),
            _queries_reaching(proxy, SLOW_SCHEMA),
        )
        with pytest.raises(CircuitOpenError) as raised:
            _search(stack, SLOW_TENANT, OUT_OF_TIME)
        assert (
            _queries_reaching(proxy, OTHER_SCHEMA),
            _queries_reaching(proxy, SLOW_SCHEMA),
        ) == reached
    finally:
        proxy.intercept = None

    time.sleep(raised.value.retry_after_s + 0.1)
    assert _source_ids(_search(stack, OTHER_TENANT, IN_TIME)) == OTHER_RANKING
    with pytest.raises(SearchTimedOut):
        _search(stack, SLOW_TENANT, OUT_OF_TIME)
    assert _source_ids(_search(stack, OTHER_TENANT, IN_TIME)) == OTHER_RANKING
