"""A worker's first search pays only for its own tenant's reads.

Each worker prepares what every search shares before it reports started, and
no first request holds the worker's event loop while a config read is open.
Vespa visits the whole content cluster to answer a config listing, so the
proxy in front of the test Vespa holds each one for ``VISIT_HOLD_S``.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import unquote_plus, urlsplit

import pytest

import cogniverse_vespa.search_backend as search_backend_module
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.main import preload_search_backend
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.runtime.integration.test_runtime_worker_admin_state import (
    _close,
    _pinned,
    _request,
)
from tests.runtime.integration.test_runtime_worker_processes import (
    MAIN_LOGGER,
    ROOT,
    SHIPPED_PROFILES,
    WORKERS,
    _records,
    _runtime,
    _serving,
    _settled,
)
from tests.utils.docker_utils import generate_unique_ports
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.recorded_endpoints import recorded_gliner_client
from tests.utils.vespa_test_helpers import deploy_tenant_schema, make_config_manager

pytestmark = pytest.mark.integration

PROFILE = "video_embeddinggemma2_sv_chunk_30s"
SCHEMA = SHIPPED_PROFILES[PROFILE]["schema_name"]
CONFIG_VISIT = "/document/v1/config_metadata/config_metadata/docid/"
CONFIG_READS = ("/document/v1/config_metadata/", "/document/v1/config_version_counter/")
BACKEND_LOGGER = "cogniverse_vespa.backend"
DISPATCHER_LOGGER = "cogniverse_runtime.agent_dispatcher"
# Every worker lists the tenants and builds each one's gateway in turn.
GATEWAYS_TIMEOUT_S = 120
SEARCH_LOGGER = "cogniverse_vespa.search_backend"
CLIENT_BUILT = "VespaSearchBackend initialized with all profiles"
STRATEGIES_LOADED = (
    f"Loaded ranking strategies for "
    f"{len(list((ROOT / 'configs/schemas').glob('*_schema.json')))} schemas"
)
VISIT_HOLD_S = 1.0
# Longest the loop may go without answering, a quarter of one held read.
LOOP_GAP_S = VISIT_HOLD_S / 4


def _hold_visits(method: str, path: str, _body: bytes) -> None:
    if method == "GET" and urlsplit(path).path == CONFIG_VISIT:
        time.sleep(VISIT_HOLD_S)


class _Liveness:
    """The longest one connection's worker took to answer ``/health/live``."""

    def __init__(self, connection) -> None:
        self._connection = connection
        self._stop = threading.Event()
        self.waits: list[float] = []
        self._thread = threading.Thread(target=self._poll)

    def _poll(self) -> None:
        while not self._stop.is_set():
            asked = time.monotonic()
            assert _request(self._connection, "GET", "/health/live") == (
                200,
                {"status": "alive"},
            )
            self.waits.append(time.monotonic() - asked)
            time.sleep(0.01)

    def __enter__(self) -> _Liveness:
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=30)
        assert self._thread.is_alive() is False


def _tenant_reads(requests, tenant: str) -> list[str]:
    """What each Vespa request naming ``tenant`` asked for, in order."""
    kinds = []
    for method, path, body in requests:
        url = unquote_plus(path)
        if path.startswith("/search/"):
            # The search client compresses the query it posts.
            asked = body if body[:2] != b"\x1f\x8b" else gzip.decompress(body)
            if tenant.replace(":", "_").encode() in asked:
                kinds.append("search")
        elif tenant not in url and tenant.replace(":", "_") not in url:
            continue
        elif "/tenant_metadata/" in url:
            kinds.append("tenant")
        elif "/config_version_counter/" in url:
            kinds.append(f"counter {url.split(tenant + ':', 1)[1]}")
        elif "selection=" in url:
            service = url.split('.service == "', 1)[1].split('"', 1)[0]
            kinds.append(f"visit {service}")
        elif url.startswith(CONFIG_VISIT):
            kinds.append(f"config {url.split(tenant + ':', 1)[1]}")
        else:
            kinds.append(f"{method} {url}")
    return kinds


@pytest.fixture
def searchable_tenant(shared_vespa):
    """A registered tenant with one deployed profile and no documents."""
    name = f"firstsearch{uuid.uuid4().hex[:8]}"
    tenant = f"{name}:{name}"
    cm = make_config_manager(shared_vespa)
    cm.add_backend_profile(
        BackendProfileConfig.from_dict(PROFILE, SHIPPED_PROFILES[PROFILE]),
        tenant_id=tenant,
    )
    deploy_tenant_schema(
        shared_vespa, tenant_id=tenant, base_schema_name=SCHEMA, config_manager=cm
    )
    backend = BackendRegistry.get_instance().get_metadata_backend(
        cm, FilesystemSchemaLoader(ROOT / "configs/schemas")
    )
    assert (
        backend.create_metadata_document(
            schema="tenant_metadata",
            doc_id=tenant,
            fields={
                "tenant_full_id": tenant,
                "org_id": name,
                "tenant_name": name,
                "created_at": int(time.time() * 1000),
                "created_by": "first-search-test",
                "status": "active",
                "schemas_deployed": [SCHEMA],
            },
        )
        is True
    )
    yield tenant
    BackendRegistry.get_instance().clear_instances()


def test_each_workers_first_search_builds_nothing_shared_and_holds_no_loop(
    tmp_path,
    workflow_state_redis_url,
    vespa_instance,
    searchable_tenant,
    remote_inference,
    semantic_embedder_env,
):
    tenant = searchable_tenant
    data_port, config_port = generate_unique_ports("first-search-proxy")
    encoder = remote_inference.resolve("vllm_omni_embed").base_url
    with (
        InterceptFaultProxy(
            f"http://localhost:{vespa_instance['http_port']}",
            _hold_visits,
            port=data_port,
        ) as vespa,
        InterceptFaultProxy(
            f"http://localhost:{vespa_instance['config_port']}", port=config_port
        ),
        _runtime(
            tmp_path,
            workflow_state_redis_url,
            extra_env={
                "BACKEND_URL": "http://127.0.0.1",
                "BACKEND_PORT": str(data_port),
                "INFERENCE_SERVICE_URLS": json.dumps({"vllm_omni_embed": encoder}),
            },
            embedder_env=semantic_embedder_env,
        ) as (process, log, port),
    ):
        workers = _serving(process, log)

        def built() -> tuple[int, int]:
            return (
                _records(log, BACKEND_LOGGER, "INFO").count(CLIENT_BUILT),
                _records(log, SEARCH_LOGGER, "INFO").count(STRATEGIES_LOADED),
            )

        built_at_start = built()
        reads, waits = {}, {}
        for pid in workers:
            pinned = _pinned(SimpleNamespace(port=port, workers=workers), 2)
            search, live = pinned[pid]
            seen = len(vespa.requests)
            with _Liveness(live) as liveness:
                status, body = _request(
                    search,
                    "POST",
                    "/search/",
                    {
                        "query": f"a dog {uuid.uuid4().hex[:6]}",
                        "tenant_id": tenant,
                        "top_k": 3,
                    },
                )
            _close(pinned)
            assert (status, body["results"]) == (200, []), body
            reads[pid] = _tenant_reads(vespa.requests[seen:], tenant)
            waits[pid] = max(liveness.waits)

        assert {pid: wait for pid, wait in waits.items() if wait > LOOP_GAP_S} == {}
        assert reads == {
            pid: [
                "tenant",
                "counter backend:backend:backend_config",
                "config backend:backend:backend_config::1",
                "visit schema_registry",
                "visit schema_deployment_intents",
                "search",
            ]
            for pid in workers
        }
        assert (built_at_start, built()) == ((WORKERS, WORKERS), (WORKERS, WORKERS))
        assert [
            line.split(" in ")[0]
            for line in _records(log, MAIN_LOGGER, "INFO")
            if line.startswith("Prepared the search backend")
        ] == ["Prepared the search backend"] * WORKERS


@pytest.fixture
def listed_tenant(shared_vespa, searchable_tenant):
    """``searchable_tenant`` under a stored organization, so the tenant
    listing each worker reads after startup holds it."""
    name = searchable_tenant.split(":")[0]
    backend = BackendRegistry.get_instance().get_metadata_backend(
        make_config_manager(shared_vespa),
        FilesystemSchemaLoader(ROOT / "configs/schemas"),
    )
    assert (
        backend.create_metadata_document(
            schema="organization_metadata",
            doc_id=name,
            fields={
                "org_id": name,
                "org_name": name,
                "created_at": int(time.time() * 1000),
                "created_by": "first-search-test",
                "status": "active",
                "tenant_count": 1,
            },
        )
        is True
    )
    return searchable_tenant


def test_each_worker_prepares_a_listed_tenant_after_startup(
    tmp_path,
    workflow_state_redis_url,
    vespa_instance,
    listed_tenant,
    semantic_embedder_env,
):
    built = sorted(
        [
            f"No gliclass inference service; GLiNER routes {listed_tenant}",
            f"Prepared the gateway of tenant {listed_tenant}",
            f"Prepared the search of tenant {listed_tenant} in ['video'] (N ms)",
        ]
        * WORKERS
    )
    with _runtime(
        tmp_path, workflow_state_redis_url, embedder_env=semantic_embedder_env
    ) as (process, log, _port):
        _serving(process, log)

        def said(level: str) -> list[str]:
            return sorted(
                re.sub(r"\([0-9.]+ ms\)", "(N ms)", message)
                for message in _records(log, DISPATCHER_LOGGER, level)
                if listed_tenant in message
            )

        assert _settled(lambda: said("INFO"), built, GATEWAYS_TIMEOUT_S) == built
        assert said("ERROR") == []


BUILD_RECORDS = (
    (BACKEND_LOGGER, CLIENT_BUILT),
    (SEARCH_LOGGER, STRATEGIES_LOADED),
    ("cogniverse_core.query.encoders", "Cached encoder for key"),
    ("cogniverse_agents.search_agent", "Initializing SearchAgent"),
    ("cogniverse_core.agents.a2a_agent", "Initialized gateway_agent"),
    ("cogniverse_agents.gateway_agent", "Initialised remote GLiNER client"),
    ("cogniverse_foundation.telemetry.manager", "Created "),
)


# The tenant's signature variants, which any request re-reads once they are
# past their refresh bound.
VARIANT_LOOKUP = (
    "counter system:admin_overrides:signature_variants",
    "visit admin_overrides",
)


def _builds(log) -> dict[str, int]:
    """How many times each thing a first request builds was built."""
    return {
        said: sum(message.startswith(said) for message in _records(log, logger, "INFO"))
        for logger, said in BUILD_RECORDS
    }


def test_a_listed_tenants_first_request_on_each_worker_builds_nothing(
    tmp_path,
    workflow_state_redis_url,
    vespa_instance,
    listed_tenant,
    remote_inference,
    semantic_embedder_env,
):
    tenant = listed_tenant
    data_port, config_port = generate_unique_ports("prepared-search-proxy")
    encoder = remote_inference.resolve("vllm_omni_embed").base_url
    prepared = [f"Prepared the search of tenant {tenant} in ['video'] (N ms)"] * WORKERS
    with (
        recorded_gliner_client(
            [], model_name=RoutingConfigUnified(tenant_id=tenant).gliner_model
        ) as gliner,
        InterceptFaultProxy(
            f"http://localhost:{vespa_instance['http_port']}", port=data_port
        ) as vespa,
        InterceptFaultProxy(
            f"http://localhost:{vespa_instance['config_port']}", port=config_port
        ),
        _runtime(
            tmp_path,
            workflow_state_redis_url,
            extra_env={
                "BACKEND_URL": "http://127.0.0.1",
                "BACKEND_PORT": str(data_port),
                "INFERENCE_SERVICE_URLS": json.dumps(
                    {"vllm_omni_embed": encoder, "gliner": gliner._url}
                ),
            },
            embedder_env=semantic_embedder_env,
        ) as (process, log, port),
    ):
        workers = _serving(process, log)

        def said() -> list[str]:
            return [
                re.sub(r"\([0-9.]+ ms\)", "(N ms)", message)
                for message in _records(log, DISPATCHER_LOGGER, "INFO")
                if message.startswith(f"Prepared the search of tenant {tenant}")
            ]

        assert _settled(said, prepared, GATEWAYS_TIMEOUT_S) == prepared
        built_before = _builds(log)
        reads, replies = {}, {}
        for pid in workers:
            pinned = _pinned(SimpleNamespace(port=port, workers=workers), 1)
            seen = len(vespa.requests)
            status, body = _request(
                pinned[pid][0],
                "POST",
                "/agents/gateway_agent/process",
                {
                    "agent_name": "gateway_agent",
                    "query": f"a dog {uuid.uuid4().hex[:6]}",
                    "context": {
                        "tenant_id": tenant,
                        "route": {"source": "video", "form": "raw_results"},
                    },
                    "top_k": 3,
                },
            )
            _close(pinned)
            replies[pid] = (status, body.get("results"), body.get("modality"))
            reads[pid] = [
                read
                for read in _tenant_reads(vespa.requests[seen:], tenant)
                if read not in VARIANT_LOOKUP
            ]

        assert replies == {pid: (200, [], "video") for pid in workers}
        assert reads == {pid: ["search"] for pid in workers}
        assert (_builds(log), built_before) == (built_before, built_before)
        assert built_before[CLIENT_BUILT] == WORKERS


@pytest.fixture
def proxied(shared_vespa, monkeypatch):
    """The runtime's backend seams over the test Vespa behind a proxy, with
    nothing built and no config held longer than its read."""
    monkeypatch.setattr(search_backend_module, "_RANKING_STRATEGIES_CACHE", None)
    BackendRegistry.get_instance().clear_instances()
    data_port, config_port = generate_unique_ports("first-search-seam")
    with (
        InterceptFaultProxy(
            f"http://localhost:{shared_vespa['http_port']}", port=data_port
        ) as vespa,
        InterceptFaultProxy(
            f"http://localhost:{shared_vespa['config_port']}", port=config_port
        ),
    ):
        store = VespaConfigStore(
            backend_url="http://127.0.0.1", backend_port=vespa.port
        )
        writer = ConfigManager(store=store)
        writer.set_system_config(
            SystemConfig(backend_url="http://127.0.0.1", backend_port=vespa.port)
        )
        loader = FilesystemSchemaLoader(ROOT / "configs/schemas")

        def fresh_manager() -> ConfigManager:
            manager = ConfigManager(store=store)
            monkeypatch.setattr(tenant_manager, "_config_manager", manager)
            return manager

        monkeypatch.setattr(tenant_manager, "_backend", None)
        monkeypatch.setattr(tenant_manager, "_schema_loader", loader)
        manager = fresh_manager()

        def resolve():
            return BackendRegistry.get_instance().get_search_backend(
                name="vespa", config_manager=manager, schema_loader=loader
            )

        yield SimpleNamespace(vespa=vespa, resolve=resolve, fresh_manager=fresh_manager)
        BackendRegistry.get_instance().clear_instances()
        store.close()


def _outage(method: str, path: str, _body: bytes):
    if method == "GET" and path.startswith(CONFIG_READS):
        return 503, {"message": "config store down"}
    return None


def _built(caplog) -> tuple[int, int]:
    said = [record.getMessage() for record in caplog.records]
    return said.count(CLIENT_BUILT), said.count(STRATEGIES_LOADED)


def _warmup_records(caplog) -> list[tuple[str, str]]:
    return [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if record.name == MAIN_LOGGER
    ]


def test_concurrent_first_uses_build_the_shared_search_client_once(proxied, caplog):
    caplog.set_level(logging.INFO)
    backend = proxied.resolve()
    callers = 8
    together = threading.Barrier(callers)

    def first_use(_):
        together.wait(timeout=30)
        backend.prepare_search()
        return backend._vespa_search_backend

    with ThreadPoolExecutor(callers) as pool:
        clients = list(pool.map(first_use, range(callers)))

    assert {id(client) for client in clients} == {id(backend._vespa_search_backend)}
    assert _built(caplog) == (1, 1)


def test_the_warm_up_waits_out_an_unavailable_store(proxied, caplog):
    caplog.set_level(logging.INFO)

    class Recovery(logging.Handler):
        """Ends the outage once the warm-up has reported it."""

        def emit(self, record):
            if record.levelname == "WARNING":
                proxied.vespa.intercept = None

    recovery = Recovery()
    logging.getLogger(MAIN_LOGGER).addHandler(recovery)
    proxied.vespa.intercept = _outage
    try:
        preload_search_backend(proxied.resolve, budget_s=60, retry_interval_s=0.01)
    finally:
        logging.getLogger(MAIN_LOGGER).removeHandler(recovery)

    assert _built(caplog) == (1, 1)
    [waiting, done] = _warmup_records(caplog)
    assert (waiting[0], waiting[1].split(": ")[:2]) == (
        "WARNING",
        [
            "Search backend is not ready (attempt 1, retrying in 0.0s)",
            "ConfigStoreUnavailableError",
        ],
    )
    assert (done[0], done[1].split(" in ")[0]) == (
        "INFO",
        "Prepared the search backend",
    )


def test_a_warm_up_that_cannot_finish_is_an_error_and_the_first_search_raises(
    proxied, caplog
):
    """The worker still starts, as it does with a store that dies after its
    startup writes; the first search meets the outage itself and the one after
    it recovers builds the client."""
    caplog.set_level(logging.INFO)
    proxied.vespa.intercept = _outage

    preload_search_backend(proxied.resolve, budget_s=0, retry_interval_s=0.01)

    [(level, message)] = _warmup_records(caplog)
    assert (level, message) == (
        "ERROR",
        "Search backend was not prepared at startup; the first search builds it",
    )
    [failure] = [
        record.exc_info[1] for record in caplog.records if record.name == MAIN_LOGGER
    ]
    assert str(failure).startswith(
        "Search backend was not ready after 1 attempt within"
    )
    assert type(failure.__cause__) is ConfigStoreUnavailableError
    assert _built(caplog) == (0, 0)

    with pytest.raises(ConfigStoreUnavailableError):
        proxied.resolve().prepare_search()
    assert _built(caplog) == (0, 0)

    proxied.vespa.intercept = None
    proxied.resolve().prepare_search()
    assert _built(caplog) == (1, 1)


def _hold_config_and_search(method: str, path: str, _body: bytes) -> None:
    if path.startswith(CONFIG_READS) or path.startswith("/search/"):
        time.sleep(VISIT_HOLD_S / 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read, answer",
    [
        (lambda name: tenant_manager.get_tenant_internal(f"{name}:{name}"), None),
        (lambda name: tenant_manager.get_organization_internal(name), None),
        (lambda name: tenant_manager.list_tenants_for_org_internal(name), []),
    ],
    ids=["tenant", "organization", "tenants-of-organization"],
)
async def test_a_registry_read_with_no_held_config_leaves_the_loop_free(
    proxied, read, answer
):
    """Resolving the metadata backend reads the system config when no copy is
    held, and a listing is a query; both wait on Vespa off the loop."""
    proxied.fresh_manager()
    BackendRegistry.get_instance().clear_instances()
    proxied.vespa.intercept = _hold_config_and_search
    seen = len(proxied.vespa.requests)

    gaps, beat = [], time.monotonic()
    task = asyncio.create_task(read(f"absent{uuid.uuid4().hex[:8]}"))
    while not task.done():
        await asyncio.sleep(0.01)
        now = time.monotonic()
        gaps.append(now - beat)
        beat = now

    assert await task == answer
    held = [
        path
        for _, path, _ in proxied.vespa.requests[seen:]
        if path.startswith((*CONFIG_READS, "/search/"))
    ]
    assert held[0].startswith(CONFIG_READS)
    assert [gap for gap in gaps if gap > LOOP_GAP_S] == []


@pytest.mark.asyncio
async def test_a_caller_cancelled_while_the_backend_resolves_leaves_no_checkout(
    proxied, monkeypatch
):
    backend = tenant_manager.get_backend()
    instances = BackendRegistry._backend_instances
    key = instances.key_of(backend)
    resolving, resolve_now, released = (threading.Event() for _ in range(3))
    resolve, release = tenant_manager.get_backend, instances.release

    def slow_resolve():
        resolving.set()
        assert resolve_now.wait(timeout=30) is True
        return resolve()

    def recording_release(released_key):
        release(released_key)
        if released_key == key:
            released.set()

    monkeypatch.setattr(tenant_manager, "get_backend", slow_resolve)
    monkeypatch.setattr(instances, "release", recording_release)
    task = asyncio.create_task(tenant_manager.get_tenant_internal("gone:gone"))
    assert await asyncio.to_thread(resolving.wait, 30) is True
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    resolve_now.set()

    assert await asyncio.to_thread(released.wait, 10) is True
    assert instances._leases == {}
