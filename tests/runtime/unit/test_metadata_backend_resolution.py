"""The metadata backend resolves to one instance through core and the runtime.

``BackendRegistry.get_metadata_backend`` is how code below the runtime (the
image and audio agents) reaches the cross-tenant metadata backend. The
runtime's ``tenant_manager.get_backend`` must hand out that same instance for
the same config, bound to the system tenant at the system endpoint.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cogniverse_core.registries.backend_registry import (
    BackendRegistry,
    get_backend_registry,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.admin import tenant_manager
from cogniverse_sdk.interfaces.backend import IngestionBackend
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

METADATA_URL = "http://metadata.invalid"
METADATA_PORT = 41077


class RecordingIngestionBackend(IngestionBackend):
    def __init__(self, backend_config, schema_loader, config_manager):
        self.backend_config = backend_config
        self.schema_loader = schema_loader
        self.config_manager = config_manager
        self.schema_registry = None
        self.config: dict = {}

    def initialize(self, config: dict):
        self.config = config

    def ingest_documents(self, documents, schema_name, operation_type="feed"):
        pass

    def ingest_stream(self, document_stream, schema_name):
        pass

    def update_document(self, document_id, document, schema_name=None):
        pass

    def delete_document(self, doc_id: str):
        pass

    def validate_schema(self, schema: dict) -> bool:
        return True

    def get_schema_info(self) -> dict:
        return {}

    def close(self) -> None:
        pass


@pytest.fixture
def registry():
    reg = get_backend_registry()
    saved = (
        reg._ingestion_backends.copy(),
        reg._search_backends.copy(),
        reg._full_backends.copy(),
        BackendRegistry._shared_schema_registry,
    )
    reg.clear_instances()
    BackendRegistry._shared_schema_registry = None
    reg._full_backends.pop("vespa", None)
    reg.register_ingestion("vespa", RecordingIngestionBackend)
    yield reg
    reg.clear_instances()
    (
        reg._ingestion_backends,
        reg._search_backends,
        reg._full_backends,
    ) = saved[0], saved[1], saved[2]
    BackendRegistry._shared_schema_registry = saved[3]


@pytest.fixture
def config_manager():
    store = InMemoryConfigStore()
    store.initialize()
    manager = ConfigManager(store=store)
    manager.set_system_config(
        SystemConfig(backend_url=METADATA_URL, backend_port=METADATA_PORT)
    )
    return manager


@pytest.fixture
def schema_loader():
    return FilesystemSchemaLoader(Path("configs/schemas"))


@pytest.fixture
def runtime_wired(config_manager, schema_loader):
    saved = (
        tenant_manager._config_manager,
        tenant_manager._schema_loader,
        tenant_manager._backend,
    )
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    tenant_manager.set_backend(None)
    yield
    tenant_manager.set_config_manager(saved[0])
    tenant_manager.set_schema_loader(saved[1])
    tenant_manager.set_backend(saved[2])


def test_runtime_and_core_resolve_the_same_metadata_backend(
    registry, config_manager, schema_loader, runtime_wired
):
    via_runtime = tenant_manager.get_backend()
    via_core = registry.get_metadata_backend(config_manager, schema_loader)

    assert via_core is via_runtime
    assert type(via_core) is RecordingIngestionBackend
    assert via_core.config == {
        "tenant_id": "system",
        "url": METADATA_URL,
        "port": METADATA_PORT,
    }
    assert (
        via_core.backend_config.tenant_id,
        via_core.backend_config.backend_type,
        via_core.backend_config.url,
        via_core.backend_config.port,
    ) == ("system", "vespa", METADATA_URL, METADATA_PORT)
    assert list(registry._backend_instances.keys()) == [
        f"ingestion_vespa_system@{METADATA_URL}:{METADATA_PORT}"
    ]


def test_metadata_backend_requires_a_schema_loader(registry, config_manager):
    with pytest.raises(ValueError, match="^schema_loader is required"):
        registry.get_metadata_backend(config_manager, None)
    assert list(registry._backend_instances.keys()) == []


def test_metadata_backend_requires_a_config_manager(registry, schema_loader):
    with pytest.raises(ValueError, match="^config_manager is required"):
        registry.get_metadata_backend(None, schema_loader)
    assert list(registry._backend_instances.keys()) == []


def test_concurrent_first_resolutions_share_one_backend(
    registry, config_manager, schema_loader
):
    callers = 8
    barrier = threading.Barrier(callers)
    built = []
    built_lock = threading.Lock()

    class CountingBackend(RecordingIngestionBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            with built_lock:
                built.append(self)
            # Hold every builder inside construction until all have started,
            # so each caller misses the cache and builds its own instance.
            barrier.wait(timeout=5)

    registry.register_ingestion("vespa", CountingBackend)
    with ThreadPoolExecutor(max_workers=callers) as pool:
        resolved = list(
            pool.map(
                lambda _: registry.get_metadata_backend(config_manager, schema_loader),
                range(callers),
            )
        )

    assert len(built) == callers
    assert {id(backend) for backend in resolved} == {id(resolved[0])}
    assert resolved[0] in built
    assert list(registry._backend_instances.keys()) == [
        f"ingestion_vespa_system@{METADATA_URL}:{METADATA_PORT}"
    ]


class _UnavailableStore(InMemoryConfigStore):
    def get_config(self, *args, **kwargs):
        raise ConfigStoreUnavailableError("config store at metadata.invalid refused")


def test_config_store_outage_raises_instead_of_building(registry, schema_loader):
    store = _UnavailableStore()
    store.initialize()
    manager = ConfigManager(store=store)

    with pytest.raises(
        ConfigStoreUnavailableError, match="^config store at metadata.invalid refused$"
    ):
        registry.get_metadata_backend(manager, schema_loader)
    assert list(registry._backend_instances.keys()) == []
