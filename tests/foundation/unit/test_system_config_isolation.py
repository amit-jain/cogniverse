"""get_system_config must hand out an isolated copy.

The system config is cached on the ConfigManager instance and shared across
every reader. Returning the cached instance directly let a caller that mutated
a field (the get-modify-set path) or a nested dict poison the shared cache that
concurrent readers see. get_system_config returns a deep copy so a caller's
mutation is confined to its own copy.
"""

from __future__ import annotations

import pytest

from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _manager() -> ConfigManager:
    return ConfigManager(store=InMemoryConfigStore())


def test_scalar_field_mutation_does_not_poison_cache():
    cm = _manager()
    a = cm.get_system_config()
    original_port = a.backend_port

    a.backend_port = 99999

    b = cm.get_system_config()
    assert b.backend_port == original_port, "cache poisoned by a caller mutation"


def test_nested_dict_mutation_does_not_poison_cache():
    cm = _manager()
    a = cm.get_system_config()

    a.inference_service_urls["poison"] = "http://evil"

    b = cm.get_system_config()
    assert "poison" not in b.inference_service_urls


def test_get_modify_set_round_trip_persists():
    cm = _manager()
    cfg = cm.get_system_config()
    cfg.inference_service_urls = dict(cfg.inference_service_urls)
    cfg.inference_service_urls["vllm_colpali"] = "http://encoder:8000"
    cm.set_system_config(cfg)

    reread = cm.get_system_config()
    assert reread.inference_service_urls["vllm_colpali"] == "http://encoder:8000"


def test_setter_input_mutation_does_not_poison_cache():
    cm = _manager()
    config = SystemConfig(llm_model="persisted-model")
    cm.set_system_config(config)

    config.llm_model = "caller-mutated-model"

    assert cm.get_system_config().llm_model == "persisted-model"


def test_a_saved_system_api_key_is_stored_and_read_back_whole():
    """set_system_config persists the real key; another manager over the
    store reads it, not the display redaction."""
    store = InMemoryConfigStore()
    ConfigManager(store=store).set_system_config(
        SystemConfig(llm_api_key="sk-live-123", llm_model="m")
    )

    reread = ConfigManager(store=store).get_system_config()
    assert (reread.llm_api_key, reread.llm_model) == ("sk-live-123", "m")
    assert SystemConfig(llm_api_key="sk-live-123").to_dict()["llm_api_key"] == "***"
    assert SystemConfig().to_dict()["llm_api_key"] is None


def test_application_name_survives_config_store_round_trip():
    """application_name is the Vespa application-package name. to_dict wrote it
    but from_dict dropped it, so a custom value silently reverted to
    'cogniverse' on the next cold load (a fresh process/replica)."""
    store = InMemoryConfigStore()
    ConfigManager(store=store).set_system_config(
        SystemConfig(application_name="acme-cogniverse")
    )

    # A fresh manager reads cold from the store via from_dict (the writing
    # manager's instance cache would otherwise mask the serialization gap).
    reloaded = ConfigManager(store=store).get_system_config()
    assert reloaded.application_name == "acme-cogniverse"


def test_application_name_defaults_when_absent():
    assert SystemConfig.from_dict({}).application_name == "cogniverse"


def test_system_config_serializes_exactly_its_fields():
    """Every serialized key is a field from_dict reads back, and nothing else."""
    serialized = SystemConfig().to_dict(redact=False)
    assert list(serialized) == [
        "summarizer_agent_url",
        "ingestion_api_url",
        "search_backend",
        "backend_url",
        "backend_port",
        "application_name",
        "llm_model",
        "base_url",
        "llm_api_key",
        "semantic_router",
        "telemetry_url",
        "telemetry_collector_endpoint",
        "video_processing_profiles",
        "agents",
        "agent_registry_url",
        "colpali_inference_url",
        "inference_service_urls",
        "embedding_model",
        "iter_retrieval_max_iter",
        "iter_retrieval_token_budget",
        "iter_retrieval_wall_clock_ms",
        "redis_url",
        "adapter_cache_dir",
        "minio_endpoint",
        "environment",
        "metadata",
    ]
    assert SystemConfig.from_dict(serialized).to_dict(redact=False) == serialized
