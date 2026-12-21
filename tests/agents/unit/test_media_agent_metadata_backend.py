"""The image and audio agents check their tenant's schema through core.

With no dispatcher-verified schema state, each agent resolves the metadata
backend from core's ``BackendRegistry`` with its own config manager and schema
loader, and asks that backend whether the tenant's schema is deployed.
"""

from pathlib import Path

import pytest

from cogniverse_agents.audio_analysis_agent import (
    AudioAnalysisAgent,
    AudioAnalysisDeps,
)
from cogniverse_agents.image_search_agent import ImageSearchAgent, ImageSearchDeps
from cogniverse_core.agents.base import AgentConfigurationError
from cogniverse_core.registries.backend_registry import (
    BackendRegistry,
    get_backend_registry,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_sdk.interfaces.backend import IngestionBackend
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

METADATA_URL = "http://metadata.invalid"
METADATA_PORT = 41078


class SchemaRecordingBackend(IngestionBackend):
    """Answers schema_exists from a fixed set of (schema, tenant) pairs."""

    deployed: set = set()

    def __init__(self, backend_config, schema_loader, config_manager):
        self.backend_config = backend_config
        self.schema_loader = schema_loader
        self.config_manager = config_manager
        self.schema_registry = None
        self.config: dict = {}
        self.asked: list = []

    def initialize(self, config: dict):
        self.config = config

    def schema_exists(self, schema_name, tenant_id=None):
        self.asked.append((schema_name, tenant_id))
        return (schema_name, tenant_id) in self.deployed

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
    reg.register_ingestion("vespa", SchemaRecordingBackend)
    SchemaRecordingBackend.deployed = {
        ("image_embeddinggemma2_sv", "acme:images"),
        ("audio_content", "acme:audio"),
    }
    yield reg
    reg.clear_instances()
    for table, original in zip(
        (
            BackendRegistry._ingestion_backends,
            BackendRegistry._search_backends,
            BackendRegistry._full_backends,
        ),
        saved[:3],
    ):
        table.clear()
        table.update(original)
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


def _image_agent(tenant_id, config_manager, schema_loader):
    return ImageSearchAgent(
        deps=ImageSearchDeps(
            tenant_id=tenant_id,
            image_profile="image_embeddinggemma2_sv",
            image_schema="image_embeddinggemma2_sv",
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
    )


def _audio_agent(tenant_id, config_manager, schema_loader):
    return AudioAnalysisAgent(
        deps=AudioAnalysisDeps(
            audio_profile="audio_clap_semantic",
            audio_schema="audio_content",
            acoustic_service="clap_embed",
            tenant_id=tenant_id,
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
    )


def test_image_agent_reads_schema_state_from_the_core_metadata_backend(
    registry, config_manager, schema_loader
):
    deployed = _image_agent("acme:images", config_manager, schema_loader)
    missing = _image_agent("acme:audio", config_manager, schema_loader)

    assert (deployed._image_schema_exists(), missing._image_schema_exists()) == (
        True,
        False,
    )
    backend = registry.get_metadata_backend(config_manager, schema_loader)
    assert backend.asked == [
        ("image_embeddinggemma2_sv", "acme:images"),
        ("image_embeddinggemma2_sv", "acme:audio"),
    ]
    assert backend.config == {
        "tenant_id": "system",
        "url": METADATA_URL,
        "port": METADATA_PORT,
    }
    assert backend.schema_loader is schema_loader
    assert backend.config_manager is config_manager


def test_audio_agent_reads_schema_state_from_the_core_metadata_backend(
    registry, config_manager, schema_loader
):
    deployed = _audio_agent("acme:audio", config_manager, schema_loader)
    missing = _audio_agent("acme:images", config_manager, schema_loader)

    assert (deployed._audio_schema_exists(), missing._audio_schema_exists()) == (
        True,
        False,
    )
    backend = registry.get_metadata_backend(config_manager, schema_loader)
    assert backend.asked == [
        ("audio_content", "acme:audio"),
        ("audio_content", "acme:images"),
    ]
    assert backend.config == {
        "tenant_id": "system",
        "url": METADATA_URL,
        "port": METADATA_PORT,
    }


def test_image_agent_without_a_config_manager_refuses_the_schema_check(
    registry, schema_loader
):
    agent = ImageSearchAgent(
        deps=ImageSearchDeps(
            tenant_id="acme:images",
            image_profile="image_embeddinggemma2_sv",
            image_schema="image_embeddinggemma2_sv",
            schema_loader=schema_loader,
        )
    )

    with pytest.raises(
        AgentConfigurationError,
        match="^ImageSearchAgent has no config_manager bound",
    ):
        agent._image_schema_exists()
    assert list(registry._backend_instances.keys()) == []


def test_image_agent_without_a_schema_loader_refuses_the_schema_check(
    registry, config_manager
):
    agent = ImageSearchAgent(
        deps=ImageSearchDeps(
            tenant_id="acme:images",
            image_profile="image_embeddinggemma2_sv",
            image_schema="image_embeddinggemma2_sv",
            config_manager=config_manager,
        )
    )

    with pytest.raises(
        ValueError, match="^schema_loader is required for the metadata backend$"
    ):
        agent._image_schema_exists()
    assert list(registry._backend_instances.keys()) == []
