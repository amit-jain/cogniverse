"""A gateway request reads which schemas its tenant has deployed once, beside
the routing decision, and its later steps are answered from that read.

A test-owned Vespa holds the config store and the schema registry; the
tenants' schemas are deployed, registered and withdrawn through the schema
registry, by this process or by a second one. The gateway's GLiNER answers
from a recording over HTTP and each downstream search is replaced at the
dispatcher's own seam, so no model is called. Registry reads are counted at
the store the dispatcher reads, by method and service.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.router_vocabulary import ROUTER_SOURCES
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.registries.exceptions import RegistryStorageError
from cogniverse_core.registries.schema_deployment_intents import (
    _SERVICE as INTENTS_SERVICE,
)
from cogniverse_core.registries.schema_deployment_intents import (
    SchemaDeploymentIntents,
)
from cogniverse_core.registries.schema_registry import (
    DEPLOYED_SCHEMAS_MAX_STALENESS_S,
    DEPLOYED_SCHEMAS_REFRESH_S,
    SCHEMA_REGISTRY_SERVICE,
    DeployedSchemaNames,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.recorded_endpoints import recorded_gliner_client
from tests.utils.vespa_docker import VespaDockerManager

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

_REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = _REPO_ROOT / "configs" / "schemas"
_SHIPPED = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_PROFILES = _SHIPPED["backend"]["profiles"]
_DEFAULTS = _SHIPPED["backend"]["default_profiles"]
# Every embedding service resolves to an address nothing listens on: a test
# that reached a model would fail on it.
_SERVICE_URLS = {
    service: "http://127.0.0.1:9"
    for data in _PROFILES.values()
    for service in (data.get("inference_services") or {}).values()
}

TEXT_PROFILE = _DEFAULTS["document"]["beside"][0]
PAGE_PROFILE = _DEFAULTS["document"]["profile"]
IMAGE_PROFILE = _DEFAULTS["image"]["profile"]
AUDIO_PROFILE = _DEFAULTS["audio"]["profile"]
WIKI_PROFILE = _DEFAULTS["wiki"]["profile"]

ALPHA = "searchwaits:alpha"
BETA = "searchwaits:beta"
TENANT_PROFILES = {
    ALPHA: (TEXT_PROFILE, PAGE_PROFILE, IMAGE_PROFILE, AUDIO_PROFILE, WIKI_PROFILE),
    BETA: (TEXT_PROFILE,),
}

# One lookup of a tenant's deployed schemas: its registry rows and the
# deployment journal.
ONE_LOOKUP = Counter(
    {
        ("list_configs", SCHEMA_REGISTRY_SERVICE): 1,
        ("list_all_configs", INTENTS_SERVICE): 1,
    }
)
NO_LOOKUP: Counter = Counter()

# Nothing listens here; below the range test Vespa containers are given.
DEAD_STORE_PORT = 29074

DOCUMENT_QUERY = "find the document about harbour dredging"
WIKI_QUERY = "what does the wiki say about hive inspections"
CONCURRENT = 8


def _schema(profile: str) -> str:
    return _PROFILES[profile]["schema_name"]


# (page profile, text profile, deployed schemas) of each tenant's document
# search.
DOCUMENT_TARGET = {
    ALPHA: (PAGE_PROFILE, TEXT_PROFILE, (_schema(PAGE_PROFILE), _schema(TEXT_PROFILE))),
    BETA: (PAGE_PROFILE, TEXT_PROFILE, (_schema(TEXT_PROFILE),)),
}


def _document_target(agent) -> tuple:
    deps = agent.deps
    return (deps.visual_profile, deps.text_profile, deps.deployed_document_schemas)


# ((photo profile, schema), (audio profile, schema, acoustic service)) of each
# tenant's photo and audio searches; None for a kind it has deployed nothing of.
MEDIA_TARGET = {
    ALPHA: (
        (IMAGE_PROFILE, _schema(IMAGE_PROFILE)),
        (
            AUDIO_PROFILE,
            _schema(AUDIO_PROFILE),
            _PROFILES[AUDIO_PROFILE]["inference_services"]["acoustic_embedding"],
        ),
    ),
    BETA: (None, None),
}


async def _media_target(dispatcher: AgentDispatcher, tenant_id: str) -> tuple:
    photo = await dispatcher._photo_search_agent(tenant_id)
    audio = await dispatcher._audio_search_agent(tenant_id)
    return (
        None if photo is None else (photo._image_profile, photo._image_schema),
        None
        if audio is None
        else (audio._audio_profile, audio._audio_schema, audio._acoustic_service),
    )


def _sources(profiles) -> tuple:
    """The sources ``profiles`` are searched in, in router order."""
    types = {_PROFILES[name]["type"] for name in profiles}
    return tuple(source for source in ROUTER_SOURCES if source in types)


def _beside(profiles, routed: str, paired: tuple) -> tuple:
    """What a query routed to ``routed`` is also searched in, for a tenant
    holding ``profiles``."""
    served = _sources(profiles)
    wanted = (*(paired if routed in served else ()), "wiki")
    return tuple(source for source in wanted if source in served)


class _Reads:
    """Every read the store served, as (method, service, tenant). ``before``,
    when set, runs ahead of each read with (method, service)."""

    def __init__(self) -> None:
        self.seen: list = []
        self.before = None
        self._lock = threading.Lock()

    def record(self, method: str, kwargs: dict) -> None:
        with self._lock:
            self.seen.append((method, kwargs.get("service"), kwargs.get("tenant_id")))
        if self.before is not None:
            self.before(method, kwargs.get("service"))

    def clear(self) -> None:
        with self._lock:
            self.seen.clear()

    def lookups(self) -> Counter:
        """The schema-registry and deployment-journal reads, by (method,
        service)."""
        with self._lock:
            return Counter(
                (method, service)
                for method, service, _ in self.seen
                if service in (SCHEMA_REGISTRY_SERVICE, INTENTS_SERVICE)
            )

    def lookup_tenants(self) -> list:
        """The tenant of each schema-registry read, in order."""
        with self._lock:
            return [
                tenant
                for _, service, tenant in self.seen
                if service == SCHEMA_REGISTRY_SERVICE
            ]


@pytest.fixture(scope="module")
def waits_vespa():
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
    info = manager.start_container("search-request-waits")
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


class Stack:
    def __init__(self, vespa, config_manager, schema_loader) -> None:
        self.vespa = vespa
        self.config_manager = config_manager
        self.schema_loader = schema_loader

    def registry(self, tenant_id: str):
        """The schema registry of ``tenant_id``'s ingestion backend."""
        from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (  # noqa: E501
            BackendFactory,
        )

        return BackendFactory.create(
            "vespa",
            tenant_id,
            {},
            config_manager=self.config_manager,
            schema_loader=self.schema_loader,
        ).schema_registry

    def registration(self, tenant_id: str, profile: str) -> dict:
        """The registry row recording ``profile``'s schema as deployed."""
        base = _schema(profile)
        full = f"{base}_{canonical_tenant_id(tenant_id).replace(':', '_')}"
        return {
            "tenant_id": tenant_id,
            "base_schema_name": base,
            "full_schema_name": full,
            "schema_definition": json.dumps(
                {**self.schema_loader.load_schema(base), "name": full}
            ),
        }

    def register(self, tenant_id: str, profile: str) -> None:
        self.registry(tenant_id).register_schema(
            **self.registration(tenant_id, profile)
        )

    def unregister(self, tenant_id: str, profile: str) -> None:
        self.registry(tenant_id).unregister_schema(tenant_id, _schema(profile))


@pytest.fixture(scope="module")
def stack(waits_vespa):
    http_port = waits_vespa["http_port"]
    BackendRegistry.clear_instances()
    schema_loader = FilesystemSchemaLoader(SCHEMAS_DIR)
    with recorded_gliner_client(
        [], model_name=RoutingConfigUnified(tenant_id=ALPHA).gliner_model
    ) as gliner:
        config_manager = ConfigManager(
            store=VespaConfigStore(
                backend_url="http://localhost", backend_port=http_port
            )
        )
        config_manager.set_system_config(
            SystemConfig(
                backend_url="http://localhost",
                backend_port=http_port,
                inference_service_urls={**_SERVICE_URLS, "gliner": gliner._url},
            )
        )
        previous = (tenant_manager._config_manager, tenant_manager._schema_loader)
        tenant_manager.set_config_manager(config_manager)
        tenant_manager.set_schema_loader(schema_loader)
        built = Stack(waits_vespa, config_manager, schema_loader)
        try:
            for tenant_id, profiles in TENANT_PROFILES.items():
                for name in profiles:
                    config_manager.add_backend_profile(
                        BackendProfileConfig.from_dict(name, _PROFILES[name]),
                        tenant_id=tenant_id,
                    )
                built.registry(tenant_id).deploy_schemas(
                    tenant_id, [_schema(name) for name in profiles]
                )
            yield built
        finally:
            tenant_manager.set_config_manager(previous[0])
            tenant_manager.set_schema_loader(previous[1])
            BackendRegistry.clear_instances()


@pytest.fixture
def reads(stack, monkeypatch) -> _Reads:
    """Every read the stack's config store serves from here on."""
    store = stack.config_manager.store
    seen = _Reads()
    for method in (
        "get_config",
        "get_config_history",
        "list_configs",
        "list_all_configs",
    ):
        original = getattr(store, method)

        def counting(*args, _method=method, _original=original, **kwargs):
            seen.record(_method, kwargs)
            return _original(*args, **kwargs)

        monkeypatch.setattr(store, method, counting)
    return seen


class _SearchesReplaced(AgentDispatcher):
    """Answers each downstream search with a reply naming it, and records the
    searches in the order they began."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.searched: list = []

    async def _execute_downstream_agent(self, agent_name, query, tenant_id, top_k, **_):
        self.searched.append(("routed", agent_name))
        return {
            "status": "success",
            "agent": agent_name,
            "message": f"Found 1 results for '{query}'",
            "results_count": 1,
            "results": [{"id": f"{agent_name}-hit", "score": 0.9}],
        }

    async def _search_beside(self, source, query, tenant_id, top_k, *_, **__):
        self.searched.append(("beside", source))
        return {
            "agent": f"{source}_agent",
            "profile": None,
            "results": [{"id": f"{source}-hit", "score": 0.5}],
            "results_count": 1,
        }


def _dispatcher(stack: Stack, cls=AgentDispatcher) -> AgentDispatcher:
    registry = AgentRegistry(tenant_id=ALPHA, config_manager=stack.config_manager)
    for name in (
        "gateway_agent",
        "search_plan_agent",
        "cited_answer_agent",
        "document_agent",
        "wiki_search_agent",
    ):
        entry = _SHIPPED["agents"][name]
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url=entry["url"],
                capabilities=list(entry["capabilities"]),
                modalities=list(entry.get("modalities", [])),
            )
        )
    return cls(
        agent_registry=registry,
        config_manager=stack.config_manager,
        schema_loader=stack.schema_loader,
    )


@contextlib.contextmanager
def _unretrieved():
    """What the running loop logs for a failure nothing retrieved."""
    loop = asyncio.get_running_loop()
    messages: list = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(
        lambda _, context: messages.append(context.get("message"))
    )
    try:
        yield messages
    finally:
        loop.set_exception_handler(previous)


async def _settled(dispatcher: AgentDispatcher) -> None:
    """Until the dispatcher's background reads have finished."""
    while dispatcher._background_tasks:
        await asyncio.sleep(0.01)
    gc.collect()
    await asyncio.sleep(0)


async def test_a_tenants_requests_read_its_deployed_schemas_once(stack, reads):
    dispatcher = _dispatcher(stack)

    began = time.monotonic()
    first = await dispatcher._sources_beside("document", ALPHA, ("image",))
    cold_reads = reads.lookups()
    cold_s = time.monotonic() - began
    reads.clear()
    began = time.monotonic()
    later = [
        await dispatcher._sources_beside("document", ALPHA, ("image",))
        for _ in range(20)
    ]
    warm_s = (time.monotonic() - began) / 20
    elapsed = cold_s + 20 * warm_s

    print(f"TIMING sources beside: first {cold_s:.4f}s, then {warm_s:.4f}s a read")
    assert elapsed < DEPLOYED_SCHEMAS_REFRESH_S, (
        f"21 reads took {elapsed:.1f}s, past the {DEPLOYED_SCHEMAS_REFRESH_S}s "
        "refresh age"
    )
    assert first == _beside(TENANT_PROFILES[ALPHA], "document", ("image",))
    assert first == ("image", "wiki")
    assert cold_reads == ONE_LOOKUP
    assert later == [("image", "wiki")] * 20
    assert reads.lookups() == NO_LOOKUP


async def test_the_dispatcher_holds_deployed_schemas_on_the_shipped_bounds(stack):
    dispatcher = _dispatcher(stack)
    reader = dispatcher._deployed_schema_names

    planned = await asyncio.to_thread(dispatcher._served_sources, ALPHA)

    assert type(reader) is DeployedSchemaNames
    assert reader.config_manager is stack.config_manager
    assert (reader.refresh_after_s, reader.max_staleness_s) == (
        DEPLOYED_SCHEMAS_REFRESH_S,
        DEPLOYED_SCHEMAS_MAX_STALENESS_S,
    )
    assert planned == _sources(TENANT_PROFILES[ALPHA])
    assert planned == ("image", "audio", "document", "wiki")
    assert reader.names(ALPHA) == frozenset(
        _schema(name) for name in TENANT_PROFILES[ALPHA]
    )
    assert reader.names(BETA) == frozenset({_schema(TEXT_PROFILE)})


async def test_concurrent_first_requests_share_one_read_a_tenant(stack, reads):
    """Every request of both tenants is inside its read while the first
    registry read of each tenant is held; each tenant's requests then share
    that one lookup and get their own tenant's sources."""
    entered: list = []
    release = threading.Event()

    class _Counted(AgentDispatcher):
        def _served_sources(self, tenant_id):
            entered.append(tenant_id)
            return super()._served_sources(tenant_id)

    dispatcher = _dispatcher(stack, _Counted)
    # asyncio.to_thread's default executor has too few workers on a small
    # host to hold every request at once.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=4 * CONCURRENT)
    )
    await asyncio.to_thread(stack.config_manager.list_backend_profiles, ALPHA)
    await asyncio.to_thread(stack.config_manager.list_backend_profiles, BETA)
    reads.clear()
    reads.before = lambda method, service: (
        release.wait(timeout=60) if service == SCHEMA_REGISTRY_SERVICE else None
    )

    requests = [
        asyncio.ensure_future(
            dispatcher._sources_beside("document", tenant_id, ("image",))
        )
        for _ in range(CONCURRENT)
        for tenant_id in (ALPHA, BETA)
    ]
    try:
        deadline = time.monotonic() + 30
        while len(entered) < 2 * CONCURRENT and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        held = (reads.lookups(), [request.done() for request in requests])
    finally:
        release.set()
    answers = await asyncio.gather(*requests)

    assert sorted(entered) == sorted([ALPHA, BETA] * CONCURRENT)
    assert held == (
        Counter({("list_configs", SCHEMA_REGISTRY_SERVICE): 2}),
        [False] * (2 * CONCURRENT),
    )
    assert answers[0::2] == [("image", "wiki")] * CONCURRENT
    assert answers[1::2] == [()] * CONCURRENT
    assert answers[1] == _beside(TENANT_PROFILES[BETA], "document", ("image",))
    assert reads.lookups() == Counter({key: 2 for key in ONE_LOOKUP})
    assert sorted(reads.lookup_tenants()) == [ALPHA, BETA]


async def test_the_read_begins_before_the_routing_decision_answers(stack, reads):
    """GLiNER holds its answer until the registry read has begun, so a read
    that waited for the routing decision would never begin."""
    read_began = threading.Event()
    reads.before = lambda method, service: (
        read_began.set() if service == SCHEMA_REGISTRY_SERVICE else None
    )
    seen_by_router: list = []

    def hold_the_decision() -> None:
        seen_by_router.append(read_began.wait(timeout=10))

    with recorded_gliner_client(
        [],
        model_name=RoutingConfigUnified(tenant_id=ALPHA).gliner_model,
        on_request=hold_the_decision,
    ) as gliner:
        dispatcher = _dispatcher(stack, _SearchesReplaced)
        gateway = await dispatcher._get_or_build_gateway_agent(ALPHA)
        gateway._gliner_model = gliner
        read_began.clear()
        reads.clear()

        reply = await dispatcher._execute_gateway_task(DOCUMENT_QUERY, {}, ALPHA)
        first_reads = reads.lookups()
        await _settled(dispatcher)

    assert seen_by_router == [True]
    assert (reply["gateway"]["modality"], reply["gateway"]["routed_to"]) == (
        "document",
        "document_agent",
    )
    assert dispatcher.searched == [("routed", "document_agent"), ("beside", "wiki")]
    assert reply["wiki"] == {
        "agent": "wiki_agent",
        "profile": None,
        "results": [{"id": "wiki-hit", "score": 0.5}],
        "results_count": 1,
    }
    assert first_reads == ONE_LOOKUP


async def test_a_schema_this_process_registers_or_withdraws_is_seen_at_once(
    stack, reads
):
    dispatcher = _dispatcher(stack)

    before = await dispatcher._sources_beside("document", BETA, ("audio",))
    document_before = _document_target(await dispatcher._document_search_agent(BETA))
    reads.clear()
    try:
        stack.register(BETA, AUDIO_PROFILE)
        reads.clear()
        registered = await dispatcher._sources_beside("document", BETA, ("audio",))
        registered_reads = reads.lookups()
        stack.register(BETA, WIKI_PROFILE)
        with_wiki = await dispatcher._sources_beside("document", BETA, ("audio",))
        stack.register(BETA, PAGE_PROFILE)
        with_pages = _document_target(await dispatcher._document_search_agent(BETA))
        stack.unregister(BETA, PAGE_PROFILE)
        without_pages = _document_target(await dispatcher._document_search_agent(BETA))
        stack.unregister(BETA, AUDIO_PROFILE)
        reads.clear()
        withdrawn = await dispatcher._sources_beside("document", BETA, ("audio",))
        withdrawn_reads = reads.lookups()
    finally:
        for profile in (AUDIO_PROFILE, WIKI_PROFILE, PAGE_PROFILE):
            stack.unregister(BETA, profile)

    assert before == ()
    assert registered == ("audio",)
    assert registered_reads == ONE_LOOKUP
    assert with_wiki == ("audio", "wiki")
    assert withdrawn == ("wiki",)
    assert withdrawn_reads == ONE_LOOKUP
    assert (document_before, with_pages, without_pages) == (
        DOCUMENT_TARGET[BETA],
        DOCUMENT_TARGET[ALPHA],
        DOCUMENT_TARGET[BETA],
    )


_OTHER_PROCESS = """
import json, sys
from pathlib import Path

import cogniverse_vespa  # noqa: F401
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore

http_port, config_port, tenant = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
registry = BackendRegistry.get_instance().get_ingestion_backend(
    name="vespa",
    tenant_id=tenant,
    config={"backend": {"url": "http://localhost", "port": http_port, "config_port": config_port}},
    config_manager=ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    ),
    schema_loader=FilesystemSchemaLoader(Path(sys.argv[4])),
).schema_registry
print("ready", flush=True)
for line in sys.stdin:
    action, payload = json.loads(line)
    if action == "register":
        registry.register_schema(**payload)
    else:
        registry.unregister_schema(tenant, payload)
    print("done", flush=True)
"""

# Longer than the other process takes to write one registry row; the
# within-bound checks fail loudly if it ever is not.
OTHER_PROCESS_BOUND_S = 12.0


async def test_another_processes_change_is_seen_once_the_entry_is_past_its_bound(
    stack, reads
):
    dispatcher = _dispatcher(stack)
    dispatcher._deployed_schema_names = DeployedSchemaNames(
        stack.config_manager,
        refresh_after_s=OTHER_PROCESS_BOUND_S,
        max_staleness_s=OTHER_PROCESS_BOUND_S,
    )
    other = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _OTHER_PROCESS,
            str(stack.vespa["http_port"]),
            str(stack.vespa["config_port"]),
            BETA,
            str(SCHEMAS_DIR),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def tell(action: str, payload) -> None:
        other.stdin.write(json.dumps([action, payload]) + "\n")
        other.stdin.flush()
        assert other.stdout.readline() == "done\n", other.stderr.read()

    async def document() -> tuple:
        return _document_target(await dispatcher._document_search_agent(BETA))

    async def past_the_bound(filled: float) -> None:
        await asyncio.sleep(
            max(0.0, filled + OTHER_PROCESS_BOUND_S + 0.5 - time.monotonic())
        )

    try:
        assert other.stdout.readline() == "ready\n", other.stderr.read()
        filled = time.monotonic()
        before = await dispatcher._sources_beside("document", BETA, ("image",))
        reads.clear()
        for profile in (IMAGE_PROFILE, PAGE_PROFILE):
            await asyncio.to_thread(tell, "register", stack.registration(BETA, profile))
        within = await dispatcher._sources_beside("document", BETA, ("image",))
        document_within = await document()
        within_reads = reads.lookups()
        within_after = time.monotonic() - filled
        await past_the_bound(filled)
        refilled = time.monotonic()
        after = await dispatcher._sources_beside("document", BETA, ("image",))
        document_after = await document()
        after_reads = reads.lookups()

        reads.clear()
        for profile in (IMAGE_PROFILE, PAGE_PROFILE):
            await asyncio.to_thread(tell, "unregister", _schema(profile))
        still = await dispatcher._sources_beside("document", BETA, ("image",))
        document_still = await document()
        still_reads = reads.lookups()
        still_after = time.monotonic() - refilled
        await past_the_bound(refilled)
        gone = await dispatcher._sources_beside("document", BETA, ("image",))
        document_gone = await document()
        gone_reads = reads.lookups()
    finally:
        other.kill()
        other.wait(timeout=30)
        for profile in (IMAGE_PROFILE, PAGE_PROFILE):
            stack.unregister(BETA, profile)

    assert max(within_after, still_after) < OTHER_PROCESS_BOUND_S, (
        f"the within-bound reads ran {within_after:.1f}s and {still_after:.1f}s "
        f"after their fills, past the {OTHER_PROCESS_BOUND_S}s bound"
    )
    assert before == ()
    assert (within, within_reads) == ((), NO_LOOKUP)
    assert (after, after_reads) == (("image",), ONE_LOOKUP)
    assert (still, still_reads) == (("image",), NO_LOOKUP)
    assert (gone, gone_reads) == ((), ONE_LOOKUP)
    assert (document_within, document_after, document_still, document_gone) == (
        DOCUMENT_TARGET[BETA],
        DOCUMENT_TARGET[ALPHA],
        DOCUMENT_TARGET[ALPHA],
        DOCUMENT_TARGET[BETA],
    )


async def test_a_registry_read_that_fails_midway_raises_and_holds_nothing(stack, reads):
    dispatcher = _dispatcher(stack)
    await asyncio.to_thread(stack.config_manager.list_backend_profiles, ALPHA)
    reads.clear()

    def journal_down(method: str, service: str) -> None:
        if service == INTENTS_SERVICE:
            raise ConnectionError("config store connection reset")

    reads.before = journal_down
    with pytest.raises(RegistryStorageError) as failure:
        await dispatcher._sources_beside("document", ALPHA, ("image",))
    failed_reads = reads.lookups()
    reads.before = None
    reads.clear()
    recovered = await dispatcher._sources_beside("document", ALPHA, ("image",))

    assert str(failure.value) == (
        "Cannot read deployment intents: config store connection reset"
    )
    assert type(failure.value.__cause__) is ConnectionError
    # The rows were read and the journal failed: nothing of that read is held.
    assert failed_reads == ONE_LOOKUP
    assert recovered == ("image", "wiki")
    assert reads.lookups() == ONE_LOOKUP


async def test_an_entry_past_its_bound_is_not_served_when_the_registry_is_down(
    stack, reads
):
    dispatcher = _dispatcher(stack)
    dispatcher._deployed_schema_names = DeployedSchemaNames(
        stack.config_manager, refresh_after_s=0.2, max_staleness_s=1.5
    )

    def registry_down(method: str, service: str) -> None:
        if service == SCHEMA_REGISTRY_SERVICE:
            raise ConnectionError("config store unreachable")

    warm = await dispatcher._sources_beside("document", ALPHA, ("image",))
    filled = time.monotonic()
    reads.before = registry_down
    await asyncio.sleep(0.4)
    # Past the refresh age: the entry answers while its refresh fails.
    stale = await dispatcher._sources_beside("document", ALPHA, ("image",))
    stale_after = time.monotonic() - filled
    await asyncio.sleep(max(0.0, filled + 1.6 - time.monotonic()))
    with pytest.raises(RegistryStorageError) as failure:
        await dispatcher._sources_beside("document", ALPHA, ("image",))

    assert stale_after < 1.5, f"the stale read ran {stale_after:.2f}s after the fill"
    assert (warm, stale) == (("image", "wiki"), ("image", "wiki"))
    assert str(failure.value) == (
        f"Cannot read deployed schemas for tenant '{ALPHA}': ConnectionError: "
        "config store unreachable"
    )


async def test_a_config_store_that_is_down_fails_the_read_naming_it(stack):
    down = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost", backend_port=DEAD_STORE_PORT
        )
    )
    dispatcher = AgentDispatcher(
        agent_registry=AgentRegistry(tenant_id=ALPHA, config_manager=down),
        config_manager=down,
        schema_loader=stack.schema_loader,
    )

    with pytest.raises(ConfigStoreUnavailableError) as failure:
        await dispatcher._sources_beside("document", ALPHA, ("image",))

    assert re.fullmatch(
        r"Failed to read Vespa config document after 5 attempts over [0-9.]+s: "
        r"ConnectionError: HTTPConnectionPool\(host='localhost', "
        rf"port={DEAD_STORE_PORT}\): Max retries exceeded with url: "
        r"/document/v1/config_version_counter/config_metadata/docid/"
        rf"{ALPHA.replace(':', '%3A')}%3Abackend%3Abackend%3Abackend_config "
        r".*Connection refused.*",
        str(failure.value),
    ), str(failure.value)


async def test_a_failed_early_read_fails_only_the_request_that_needs_it(stack, reads):
    """The registry is down for both requests. A query routed to documents
    needs the tenant's sources and fails on them; one routed to the wiki
    needs none and is answered, its failed early read left unraised."""
    dispatcher = _dispatcher(stack, _SearchesReplaced)
    await dispatcher._get_or_build_gateway_agent(ALPHA)

    def registry_down(method: str, service: str) -> None:
        if service == SCHEMA_REGISTRY_SERVICE:
            raise ConnectionError("config store unreachable")

    reads.before = registry_down
    with _unretrieved() as unretrieved:
        with pytest.raises(RegistryStorageError) as failure:
            await dispatcher._execute_gateway_task(DOCUMENT_QUERY, {}, ALPHA)
        wiki = await dispatcher._execute_gateway_task(WIKI_QUERY, {}, ALPHA)
        await _settled(dispatcher)

    assert str(failure.value) == (
        f"Cannot read deployed schemas for tenant '{ALPHA}': ConnectionError: "
        "config store unreachable"
    )
    assert (wiki["gateway"]["routed_to"], wiki["results"]) == (
        "wiki_search_agent",
        [{"id": "wiki_search_agent-hit", "score": 0.9}],
    )
    assert dispatcher.searched == [("routed", "wiki_search_agent")]
    assert unretrieved == []


async def test_a_document_search_is_targeted_from_the_held_schemas(stack, reads):
    dispatcher = _dispatcher(stack)

    began = time.monotonic()
    first = await dispatcher._document_search_agent(ALPHA)
    cold_reads = reads.lookups()
    cold_s = time.monotonic() - began
    reads.clear()
    began = time.monotonic()
    later = [await dispatcher._document_search_agent(ALPHA) for _ in range(10)]
    warm_s = (time.monotonic() - began) / 10
    warm_reads = reads.lookups()
    other = await dispatcher._document_search_agent(BETA)

    print(f"TIMING document agent: first {cold_s:.4f}s, then {warm_s:.4f}s a build")
    assert cold_s + 10 * warm_s < DEPLOYED_SCHEMAS_REFRESH_S
    assert [_document_target(agent) for agent in (first, *later)] == (
        [DOCUMENT_TARGET[ALPHA]] * 11
    )
    assert (cold_reads, warm_reads) == (ONE_LOOKUP, NO_LOOKUP)
    assert _document_target(other) == DOCUMENT_TARGET[BETA]
    assert reads.lookups() == ONE_LOOKUP
    assert reads.lookup_tenants() == [BETA]


async def test_a_schema_still_activating_is_a_source_and_is_not_searched(stack):
    """The tenant's page, photo and audio schemas are being activated: their
    rows have not landed. They count toward the tenant's sources, and no
    search names them, since Vespa rejects a query naming a schema it does
    not serve."""
    dispatcher = _dispatcher(stack)
    intents = SchemaDeploymentIntents(stack.config_manager.store)
    activating = (PAGE_PROFILE, IMAGE_PROFILE, AUDIO_PROFILE)
    registrations = [
        {
            **stack.registration(BETA, profile),
            "config": {},
            "deployment_time": "2026-12-01T00:00:00+00:00",
        }
        for profile in activating
    ]

    for registration in registrations:
        intents.prepare(registration, grace_s=600)
    try:
        names = await asyncio.to_thread(dispatcher._deployed_schema_names.names, BETA)
        sources = await asyncio.to_thread(dispatcher._served_sources, BETA)
        agent = await dispatcher._document_search_agent(BETA)
        media = await _media_target(dispatcher, BETA)
    finally:
        for registration in registrations:
            intents.delete(registration["full_schema_name"])
        dispatcher._deployed_schema_names.invalidate(BETA)

    assert (names, names.registered) == (
        frozenset(_schema(profile) for profile in (TEXT_PROFILE, *activating)),
        frozenset({_schema(TEXT_PROFILE)}),
    )
    assert sources == ("image", "audio", "document")
    assert _document_target(agent) == DOCUMENT_TARGET[BETA]
    assert media == MEDIA_TARGET[BETA]


async def test_concurrent_document_searches_share_one_read_a_tenant(stack, reads):
    """Every build of both tenants is waiting on its tenant's deployed
    schemas while the first registry read of each is held; each tenant's
    builds then share that one lookup and get their own tenant's target."""
    entered: list = []
    release = threading.Event()

    class _Entered(DeployedSchemaNames):
        def names(self, tenant_id):
            entered.append(tenant_id)
            return super().names(tenant_id)

    dispatcher = _dispatcher(stack)
    dispatcher._deployed_schema_names = _Entered(stack.config_manager)
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=4 * CONCURRENT)
    )
    reads.before = lambda method, service: (
        release.wait(timeout=60) if service == SCHEMA_REGISTRY_SERVICE else None
    )

    builds = [
        asyncio.ensure_future(dispatcher._document_search_agent(tenant_id))
        for _ in range(CONCURRENT)
        for tenant_id in (ALPHA, BETA)
    ]
    try:
        deadline = time.monotonic() + 30
        while len(entered) < 2 * CONCURRENT and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        held = (reads.lookups(), [build.done() for build in builds])
    finally:
        release.set()
    agents = await asyncio.gather(*builds)

    assert sorted(entered) == sorted([ALPHA, BETA] * CONCURRENT)
    assert held == (
        Counter({("list_configs", SCHEMA_REGISTRY_SERVICE): 2}),
        [False] * (2 * CONCURRENT),
    )
    assert [_document_target(agent) for agent in agents[0::2]] == (
        [DOCUMENT_TARGET[ALPHA]] * CONCURRENT
    )
    assert [_document_target(agent) for agent in agents[1::2]] == (
        [DOCUMENT_TARGET[BETA]] * CONCURRENT
    )
    assert reads.lookups() == Counter({key: 2 for key in ONE_LOOKUP})
    assert sorted(reads.lookup_tenants()) == [ALPHA, BETA]


async def test_a_document_search_fails_when_the_registry_cannot_be_read(stack, reads):
    dispatcher = _dispatcher(stack)
    dispatcher._deployed_schema_names = DeployedSchemaNames(
        stack.config_manager, refresh_after_s=0.2, max_staleness_s=1.5
    )

    def registry_down(method: str, service: str) -> None:
        if service == SCHEMA_REGISTRY_SERVICE:
            raise ConnectionError("config store unreachable")

    reads.before = registry_down
    with pytest.raises(RegistryStorageError) as cold:
        await dispatcher._document_search_agent(ALPHA)
    reads.before = None
    warm = await dispatcher._document_search_agent(ALPHA)
    filled = time.monotonic()
    reads.before = registry_down
    await asyncio.sleep(0.4)
    # Past the refresh age: the entry answers while its refresh fails.
    stale = await dispatcher._document_search_agent(ALPHA)
    stale_after = time.monotonic() - filled
    await asyncio.sleep(max(0.0, filled + 1.6 - time.monotonic()))
    with pytest.raises(RegistryStorageError) as past_bound:
        await dispatcher._document_search_agent(ALPHA)

    unreadable = (
        f"Cannot read deployed schemas for tenant '{ALPHA}': ConnectionError: "
        "config store unreachable"
    )
    assert stale_after < 1.5, f"the stale build ran {stale_after:.2f}s after the fill"
    assert (str(cold.value), str(past_bound.value)) == (unreadable, unreadable)
    assert (_document_target(warm), _document_target(stale)) == (
        DOCUMENT_TARGET[ALPHA],
        DOCUMENT_TARGET[ALPHA],
    )


async def test_photo_and_audio_searches_are_targeted_from_the_held_schemas(
    stack, reads
):
    dispatcher = _dispatcher(stack)

    first = await _media_target(dispatcher, ALPHA)
    cold_reads = reads.lookups()
    reads.clear()
    began = time.monotonic()
    later = [await _media_target(dispatcher, ALPHA) for _ in range(10)]
    warm_s = (time.monotonic() - began) / 10
    warm_reads = reads.lookups()
    other = await _media_target(dispatcher, BETA)

    print(f"TIMING photo and audio agents: {warm_s:.4f}s a pair of builds")
    assert 10 * warm_s < DEPLOYED_SCHEMAS_REFRESH_S
    assert [first, *later] == [MEDIA_TARGET[ALPHA]] * 11
    assert (cold_reads, warm_reads) == (ONE_LOOKUP, NO_LOOKUP)
    assert other == MEDIA_TARGET[BETA]
    assert reads.lookups() == ONE_LOOKUP
    assert reads.lookup_tenants() == [BETA]


async def test_concurrent_photo_and_audio_builds_share_one_read_a_tenant(stack, reads):
    """Every photo and audio build of both tenants is waiting on its
    tenant's deployed schemas while the first registry read of each is held;
    each tenant's builds then share that one lookup and get their own
    tenant's targets."""
    entered: list = []
    release = threading.Event()

    class _Entered(DeployedSchemaNames):
        def names(self, tenant_id):
            entered.append(tenant_id)
            return super().names(tenant_id)

    dispatcher = _dispatcher(stack)
    dispatcher._deployed_schema_names = _Entered(stack.config_manager)
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=4 * CONCURRENT)
    )
    reads.before = lambda method, service: (
        release.wait(timeout=60) if service == SCHEMA_REGISTRY_SERVICE else None
    )

    async def target(build) -> tuple:
        agent = await build
        if agent is None:
            return None
        if hasattr(agent, "_image_profile"):
            return (agent._image_profile, agent._image_schema)
        return (agent._audio_profile, agent._audio_schema, agent._acoustic_service)

    builds = [
        asyncio.ensure_future(target(build(tenant_id)))
        for _ in range(CONCURRENT // 2)
        for tenant_id in (ALPHA, BETA)
        for build in (dispatcher._photo_search_agent, dispatcher._audio_search_agent)
    ]
    try:
        deadline = time.monotonic() + 30
        while len(entered) < 2 * CONCURRENT and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        held = (reads.lookups(), [build.done() for build in builds])
    finally:
        release.set()
    targets = await asyncio.gather(*builds)

    assert sorted(entered) == sorted([ALPHA, BETA] * CONCURRENT)
    assert held == (
        Counter({("list_configs", SCHEMA_REGISTRY_SERVICE): 2}),
        [False] * (2 * CONCURRENT),
    )
    assert targets == [*MEDIA_TARGET[ALPHA], *MEDIA_TARGET[BETA]] * (CONCURRENT // 2)
    assert reads.lookups() == Counter({key: 2 for key in ONE_LOOKUP})
    assert sorted(reads.lookup_tenants()) == [ALPHA, BETA]


async def test_photo_and_audio_searches_follow_the_registry_and_fail_with_it(
    stack, reads
):
    """A photo or audio schema this process registers or withdraws is
    searched or dropped by the next request; a registry that cannot be read
    fails the search instead of answering that the tenant has no content."""
    dispatcher = _dispatcher(stack)

    def registry_down(method: str, service: str) -> None:
        if service == SCHEMA_REGISTRY_SERVICE:
            raise ConnectionError("config store unreachable")

    before = await _media_target(dispatcher, BETA)
    try:
        for profile in (IMAGE_PROFILE, AUDIO_PROFILE):
            stack.register(BETA, profile)
        registered = await _media_target(dispatcher, BETA)
        for profile in (IMAGE_PROFILE, AUDIO_PROFILE):
            stack.unregister(BETA, profile)
        withdrawn = await _media_target(dispatcher, BETA)
    finally:
        for profile in (IMAGE_PROFILE, AUDIO_PROFILE):
            stack.unregister(BETA, profile)
    dispatcher._deployed_schema_names.invalidate(ALPHA)
    reads.before = registry_down
    with pytest.raises(RegistryStorageError) as photo:
        await dispatcher._execute_image_search_task("a lighthouse", ALPHA, 5)
    with pytest.raises(RegistryStorageError) as audio:
        await dispatcher._execute_audio_search_task("a foghorn", ALPHA, 5)

    unreadable = (
        f"Cannot read deployed schemas for tenant '{ALPHA}': ConnectionError: "
        "config store unreachable"
    )
    assert (before, registered, withdrawn) == (
        MEDIA_TARGET[BETA],
        MEDIA_TARGET[ALPHA],
        MEDIA_TARGET[BETA],
    )
    assert (str(photo.value), str(audio.value)) == (unreadable, unreadable)
