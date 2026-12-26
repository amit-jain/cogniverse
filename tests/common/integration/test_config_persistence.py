"""
Integration tests for configuration persistence with ConfigManager.
Tests complete flow: ConfigManager → Vespa → ConfigAPIMixin → Hot Reload
"""

import logging
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.agent_config import (
    AgentConfig,
    DSPyModuleType,
    ModuleConfig,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.telemetry.config import TelemetryConfig, TelemetryLevel
from cogniverse_sdk.interfaces.config_store import ConfigScope
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.async_polling import wait_for_vespa_indexing

logger = logging.getLogger(__name__)


@pytest.mark.integration
@pytest.mark.requires_vespa
@pytest.mark.ci_fast
class TestConfigPersistence:
    """Test configuration persistence across restarts"""

    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_config.db"
            yield db_path

    @pytest.fixture(scope="class")
    def config_manager(self, vespa_instance):
        """Create ConfigManager with VespaConfigStore pointing to test Docker container"""
        http_port = vespa_instance["http_port"]
        config_port = vespa_instance["config_port"]

        # Create ConfigManager with VespaConfigStore pointing to test Docker container
        store = VespaConfigStore(
            backend_url="http://localhost",
            backend_port=http_port,
        )
        config_manager = ConfigManager(store=store)

        # Deploy metadata schemas via backend initialization
        # This must happen BEFORE using config_manager which writes to config_metadata schema
        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        logger.info(f"Creating backend for system tenant on port {http_port}")
        BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id="system",
            config={
                "backend": {
                    "url": "http://localhost",
                    "port": http_port,
                    "config_port": config_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
        logger.info("Backend created successfully - metadata schemas deployed")

        # Wait for metadata schema activation
        wait_for_vespa_indexing(delay=3, description="metadata schema activation")

        return config_manager

    def test_system_config_persistence(self, config_manager):
        """Test system configuration persists and loads"""
        # Create system config
        system_config = SystemConfig(
            summarizer_agent_url="http://localhost:9004",
            search_backend="vespa",
            llm_model="test-model",
        )

        # Persist
        config_manager.set_system_config(system_config)

        # Load back
        loaded_config = config_manager.get_system_config()

        assert loaded_config.summarizer_agent_url == "http://localhost:9004"
        assert loaded_config.llm_model == "test-model"

    def test_routing_config_persistence(self, config_manager):
        """Test routing configuration persists and loads"""
        routing_config = RoutingConfigUnified(
            tenant_id="test_tenant",
            routing_mode="ensemble",
            fast_path_confidence_threshold=0.65,
            gliner_threshold=0.5,
            optimizer_floors={
                "profile_selection": {
                    "min_samples_for_optimization": 20,
                    "min_unique_queries": 6,
                },
                "entity_extraction": {
                    "min_samples_for_optimization": 58,
                    "min_unique_queries": 15,
                },
            },
        )

        config_manager.set_routing_config(routing_config)

        loaded_config = config_manager.get_routing_config("test_tenant")

        assert loaded_config.routing_mode == "ensemble"
        assert loaded_config.fast_path_confidence_threshold == 0.65
        assert loaded_config.gliner_threshold == 0.5
        assert loaded_config.optimizer_floors == routing_config.optimizer_floors
        assert loaded_config == routing_config

    def test_telemetry_config_persistence(self, config_manager):
        """Test telemetry configuration persists and loads"""
        telemetry_config = TelemetryConfig(
            enabled=False,
            level=TelemetryLevel.VERBOSE,
            otlp_enabled=False,
            service_name="test-service",
        )

        config_manager.set_telemetry_config(telemetry_config, tenant_id="test_tenant")

        loaded_config = config_manager.get_telemetry_config("test_tenant")

        assert loaded_config.enabled is False
        assert loaded_config.level == TelemetryLevel.VERBOSE
        assert loaded_config.otlp_enabled is False
        assert loaded_config.service_name == "test-service"

    def test_agent_config_persistence(self, config_manager):
        """Test agent configuration persists and loads"""
        module_config = ModuleConfig(
            module_type=DSPyModuleType.CHAIN_OF_THOUGHT,
            signature="TestSignature",
            max_retries=5,
            temperature=0.9,
        )

        agent_config = AgentConfig(
            agent_name="test_agent",
            agent_version="2.0.0",
            agent_description="Test agent",
            agent_url="http://localhost:9999",
            capabilities=["test"],
            skills=[],
            module_config=module_config,
            llm_model="test-llm",
        )

        config_manager.set_agent_config(
            tenant_id="test_tenant", agent_name="test_agent", agent_config=agent_config
        )

        loaded_config = config_manager.get_agent_config("test_tenant", "test_agent")

        assert loaded_config.agent_name == "test_agent"
        assert loaded_config.agent_version == "2.0.0"
        assert (
            loaded_config.module_config.module_type == DSPyModuleType.CHAIN_OF_THOUGHT
        )
        assert loaded_config.module_config.max_retries == 5
        assert loaded_config.llm_model == "test-llm"

    def test_agent_history_canonicalizes_tenant_and_isolates_results(
        self, config_manager
    ):
        def agent_config(description):
            return AgentConfig(
                agent_name="history_agent",
                agent_version="1.0.0",
                agent_description=description,
                agent_url="http://localhost:9999",
                capabilities=["history"],
                skills=[],
                module_config=ModuleConfig(
                    module_type=DSPyModuleType.PREDICT,
                    signature="HistorySignature",
                ),
            )

        config_manager.set_agent_config(
            "history_acme",
            "history_agent",
            agent_config("acme first"),
        )
        config_manager.set_agent_config(
            "history_acme",
            "history_agent",
            agent_config("acme second"),
        )
        config_manager.set_agent_config(
            "history_globex",
            "history_agent",
            agent_config("globex only"),
        )

        history = config_manager.get_agent_config_history(
            "history_acme",
            "history_agent",
            limit=2,
        )

        assert [item.agent_description for item in history] == [
            "acme second",
            "acme first",
        ]

    def test_config_versioning(self, config_manager):
        """Test configuration version tracking"""
        # Create initial config
        system_config_v1 = SystemConfig(llm_model="model-v1")
        config_manager.set_system_config(system_config_v1)

        # Update config
        system_config_v2 = SystemConfig(llm_model="model-v2")
        config_manager.set_system_config(system_config_v2)

        # Update again
        system_config_v3 = SystemConfig(llm_model="model-v3")
        config_manager.set_system_config(system_config_v3)

        # Check current version
        current = config_manager.get_system_config()
        assert current.llm_model == "model-v3"

        # Check storage has all versions
        store = config_manager.store
        entry = store.get_config(
            tenant_id="_system",
            scope=ConfigScope.SYSTEM,
            service="system",
            config_key="system_config",
        )
        # Version should be at least 3 (may be higher if previous tests ran)
        assert entry.version >= 3

    def test_system_config_is_global(self, config_manager):
        """SystemConfig is system-wide — setting it overwrites the single global config."""
        config_manager.set_system_config(SystemConfig(llm_model="first-model"))
        config_manager.set_system_config(SystemConfig(llm_model="second-model"))

        loaded = config_manager.get_system_config()
        assert loaded.llm_model == "second-model"

    def test_config_survives_manager_restart(self, vespa_instance, config_manager):
        """Test configuration survives ConfigManager restart"""
        http_port = vespa_instance["http_port"]

        # Use the existing config_manager to set initial config
        system_config = SystemConfig(llm_model="persistent-model")
        config_manager.set_system_config(system_config)

        # Simulate restart by creating new manager instance with same store
        store2 = VespaConfigStore(
            backend_url="http://localhost",
            backend_port=http_port,
        )
        manager2 = ConfigManager(store=store2)

        # Load config with new instance
        loaded_config = manager2.get_system_config()

        assert loaded_config.llm_model == "persistent-model"

    def test_pinned_inference_urls_are_served_but_not_persisted(
        self, vespa_instance, config_manager
    ):
        """A process's explicit inference endpoints replace the persisted
        discovery on its own reads and never reach the store."""
        persisted = {"vllm_colpali": "http://cogniverse-vllm-colpali:8000"}
        config_manager.set_system_config(
            SystemConfig(llm_model="pinned-model", inference_service_urls=persisted)
        )

        def restarted_manager() -> ConfigManager:
            return ConfigManager(
                store=VespaConfigStore(
                    backend_url="http://localhost",
                    backend_port=vespa_instance["http_port"],
                )
            )

        pinned = restarted_manager()
        pinned.pin_inference_service_urls({"vllm_colpali": "http://127.0.0.1:59601"})
        served = pinned.get_system_config()

        assert (served.llm_model, served.inference_service_urls) == (
            "pinned-model",
            {"vllm_colpali": "http://127.0.0.1:59601"},
        )
        assert restarted_manager().get_system_config().inference_service_urls == (
            persisted
        )

    def test_export_import_configs(self, config_manager, temp_db):
        """Test configuration export and import"""
        # Use unique tenant_id to avoid state from other tests
        tenant_id = "export_test_tenant"

        # Create multiple configs
        system_config = SystemConfig(llm_model="test-model")
        routing_config = RoutingConfigUnified(
            tenant_id=tenant_id, routing_mode="tiered"
        )

        config_manager.set_system_config(system_config)
        config_manager.set_routing_config(routing_config)

        # Export
        export_path = temp_db.parent / "export.json"
        config_manager.export_configs(tenant_id, export_path)

        assert export_path.exists()

        # Verify export content
        import json

        with open(export_path) as f:
            exported = json.load(f)

        assert exported["tenant_id"] == tenant_id
        assert datetime.fromisoformat(
            exported["exported_at"]
        ).utcoffset() == timezone.utc.utcoffset(None)
        assert set(exported) == {"tenant_id", "exported_at", "configs"}
        # SystemConfig is global (not per-tenant), so only routing config is exported
        assert len(exported["configs"]) == 1

    def test_get_all_configs(self, config_manager):
        """Test retrieving all configurations for a tenant"""
        # Use unique tenant_id to avoid state from other tests
        tenant_id = "get_all_test_tenant"

        # Create multiple configs
        config_manager.set_system_config(SystemConfig(llm_model="model1"))
        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=tenant_id, routing_mode="hybrid")
        )
        config_manager.set_telemetry_config(
            TelemetryConfig(service_name="test"), tenant_id=tenant_id
        )

        # Get all configs
        all_configs = config_manager.get_all_configs(tenant_id)

        # SystemConfig is global (stored under _system), not per-tenant
        assert len(all_configs) == 2
        assert "routing:gateway_agent:routing_config" in all_configs
        assert "telemetry:telemetry:telemetry_config" in all_configs

    def test_config_stats(self, config_manager):
        """Stats count every config the store holds: distinct configs, their
        versions, tenants and per-scope versions.

        The store is shared with the other tests in this session, so the test
        pins the exact change its own writes make, under a tenant no other
        test writes.
        """
        tenant_id = f"stats_tenant_{time.time_ns()}"
        before = config_manager.get_stats()

        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=tenant_id, routing_mode="tiered"),
            tenant_id=tenant_id,
        )
        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=tenant_id, routing_mode="hybrid"),
            tenant_id=tenant_id,
        )
        config_manager.set_telemetry_config(
            TelemetryConfig(service_name="stats"), tenant_id=tenant_id
        )

        after = config_manager.get_stats()

        # Two routing versions share one config id; telemetry adds a second id.
        assert after["total_configs"] - before["total_configs"] == 2
        assert after["total_versions"] - before["total_versions"] == 3
        assert after["total_tenants"] - before["total_tenants"] == 1
        scope_delta = {
            scope: after["configs_per_scope"].get(scope, 0)
            - before["configs_per_scope"].get(scope, 0)
            for scope in set(after["configs_per_scope"])
            | set(before["configs_per_scope"])
        }
        assert {k: v for k, v in scope_delta.items() if v} == {
            ConfigScope.ROUTING.value: 2,
            ConfigScope.TELEMETRY.value: 1,
        }
        assert (after["storage_backend"], after["schema_name"]) == (
            "vespa",
            before["schema_name"],
        )
