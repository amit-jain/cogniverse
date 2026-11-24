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
"""

from __future__ import annotations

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
import pytest
import requests
from vespa.exceptions import VespaError

import cogniverse_vespa.search_backend as search_backend_module
from cogniverse_agents.search.service import SearchService
from cogniverse_agents.search.vespa_query import vespa_search_post
from cogniverse_core.common.utils.circuit_breaker import CircuitOpenError
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_vespa.search_timeout import SearchTimedOut
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.vespa_test_helpers import (
    NON_IDEAL_STATE_ANSWER,
    SOFT_TIMEOUT_ANSWER,
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
    serve_search_route,
)

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

CONFIG = json.loads(Path("configs/config.json").read_text())
BASE_SCHEMA = "video_colpali_smol500_mv_frame"
PROFILE = "timeout_frames"
RUN = uuid.uuid4().hex[:8]
SLOW_TENANT = f"tmo{RUN}:slow"
OTHER_TENANT = f"tmo{RUN}:other"
SLOW_SCHEMA = schema_full_name(BASE_SCHEMA, SLOW_TENANT)
OTHER_SCHEMA = schema_full_name(BASE_SCHEMA, OTHER_TENANT)
QUERY = "red kayak river"
OUT_OF_TIME = "bm25_only"
IN_TIME = "bm25_no_description"
BUDGET_S = 0.001
# bm25_no_description scores the title and transcript: the spoken clip holds
# every query word there, the described clip none (score 0).
SEGMENTS = {
    "clip_spoken": {
        "video_title": "clip two",
        "segment_description": "a person talks to the camera",
        "audio_transcript": "we paddled the red kayak down the river",
    },
    "clip_described": {
        "video_title": "clip one",
        "segment_description": "a red kayak drifts down the river",
        "audio_transcript": "hello there",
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
    """The shipped schema folder with ``bm25_only`` of the video schema
    given a 1 ms budget."""
    schemas = root / "schemas"
    shutil.copytree(
        "configs/schemas",
        schemas,
        ignore=shutil.ignore_patterns("ranking_strategies.json"),
    )
    path = schemas / f"{BASE_SCHEMA}_schema.json"
    schema = json.loads(path.read_text())
    [profile] = [p for p in schema["rank_profiles"] if p["name"] == OUT_OF_TIME]
    profile["timeout"] = BUDGET_S
    path.write_text(json.dumps(schema))
    return schemas


def _routed_config_manager(shared_vespa, port: int):
    """Profiles stored in the real Vespa; searches sent to ``port``."""
    config_manager = make_config_manager(shared_vespa)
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
    with InterceptFaultProxy(vespa_url) as proxy:
        config_manager = _routed_config_manager(shared_vespa, proxy.port)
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
            }
    BackendRegistry.clear_instances()
    search_backend_module._RANKING_STRATEGIES_CACHE = None


def _queries_reaching(proxy: InterceptFaultProxy, schema: str) -> int:
    with proxy._lock:
        seen = list(proxy.requests)
    return sum(
        1
        for method, path, body in seen
        if method == "POST"
        and path.startswith("/search/")
        and f" from {schema} " in json.loads(body or b"{}").get("yql", "")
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
                "timeout": "1ms",
            },
            10,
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
                    "Ranking 'bm25_no_description' ran out of its 2 s budget for "
                    "this query."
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
            10,
            correlation_id="image_search_agent:slow",
        )

    timed_out = raised.value
    assert (
        timed_out.schema,
        timed_out.ranking,
        timed_out.timeout_s,
        timed_out.correlation_id,
    ) == (SLOW_SCHEMA, IN_TIME, None, "image_search_agent:slow")
    assert _queries_reaching(proxy, SLOW_SCHEMA) - before == 1


@pytest.fixture
def dead_endpoint(stack):
    """Searches sent to a closed port; the stored system config, which every
    config manager on this Vespa reads, is put back afterwards."""
    config_manager = _routed_config_manager(stack["shared_vespa"], _closed_port())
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
