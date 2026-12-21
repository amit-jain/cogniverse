"""The active-adapter lookup against a real Vespa adapter_registry.

A registered and activated adapter is what profile selection binds and what
the path lookup resolves; a tenant with no adapter row runs on the base model;
a registry nobody listens on raises naming the registry and the tenant.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import uuid
from types import SimpleNamespace

import dspy
import pytest

from cogniverse_agents import adapter_loader
from cogniverse_agents.adapter_loader import (
    ActiveAdapterResolver,
    AdapterLookupError,
    adapter_lm_context,
    get_active_adapter_path,
)

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]


def _store(port: int):
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    return VespaAdapterStore(backend_url="http://localhost", backend_port=port)


def _dead_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _config_manager():
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _profile_selection_agent(tenant_id: str, config_manager):
    from cogniverse_agents.profile_selection_agent import ProfileSelectionAgent

    agent = object.__new__(ProfileSelectionAgent)
    agent._artifact_tenant_id = tenant_id
    agent._config_manager = config_manager
    agent.deps = SimpleNamespace(tenant_id=tenant_id)
    return agent


class _RecordingModule:
    def __init__(self) -> None:
        self.models: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, **kwargs):
        with self._lock:
            self.models.append(dspy.settings.lm.model)
        return dspy.Prediction(selected_profile="video_embeddinggemma2_sv_chunk_30s")


@pytest.mark.asyncio
async def test_the_activated_adapter_is_what_the_call_path_resolves(
    vespa_adapter_registry, tmp_path
):
    registry = vespa_adapter_registry
    tenant_id = f"adapters:{uuid.uuid4().hex[:12]}"
    weights = tmp_path / "profile_lora"
    weights.mkdir()
    (weights / "adapter_config.json").write_text("{}")
    adapter_id = registry.register_adapter(
        tenant_id=tenant_id,
        name="profile_sft_resolved",
        version="1.0.0",
        base_model="google/gemma-4-e4b-it",
        model_type="llm",
        training_method="sft",
        adapter_path=str(weights),
        adapter_uri=f"file://{weights}",
        agent_type="profile_selection",
    )
    registry.activate_adapter(adapter_id)

    path = await asyncio.to_thread(
        get_active_adapter_path,
        tenant_id,
        "profile_selection",
        str(tmp_path / "cache"),
    )
    assert path == str(weights)

    module = _RecordingModule()
    agent = _profile_selection_agent(tenant_id, _config_manager())
    await asyncio.gather(
        *(agent.call_dspy(module, output_field="selected_profile") for _ in range(5))
    )
    assert module.models == ["openai/profile_sft_resolved"] * 5


@pytest.mark.asyncio
async def test_a_tenant_without_an_adapter_row_runs_on_the_base_model(
    vespa_adapter_registry,
):
    tenant_id = f"adapters:{uuid.uuid4().hex[:12]}"
    base = dspy.LM("openai/base-model", api_base="http://base/v1", api_key="k")
    module = _RecordingModule()
    agent = _profile_selection_agent(tenant_id, _config_manager())

    with dspy.context(lm=base):
        await agent.call_dspy(module, output_field="selected_profile")
        context = await adapter_lm_context(tenant_id, "profile_selection")

    assert module.models == ["openai/base-model"]
    with dspy.context(lm=base):
        with context:
            assert dspy.settings.lm is base
    assert (
        await adapter_loader.active_adapter_resolver().resolve_async(
            tenant_id, "profile_selection"
        )
        is None
    )


@pytest.mark.asyncio
async def test_a_registry_nobody_listens_on_raises_naming_the_tenant(monkeypatch):
    from cogniverse_core.adapters import AdapterRegistry

    port = _dead_port()
    dead = AdapterRegistry(store=_store(port))
    monkeypatch.setattr(
        adapter_loader,
        "_RESOLVER",
        ActiveAdapterResolver(registry_factory=lambda: dead),
    )
    tenant_id = "adapters:down"
    module = _RecordingModule()
    agent = _profile_selection_agent(tenant_id, _config_manager())

    with pytest.raises(AdapterLookupError) as raised:
        await agent.call_dspy(module, output_field="selected_profile")

    message = str(raised.value)
    assert message.startswith(
        "adapter registry lookup failed for tenant 'adapters:down', agent type "
        "'profile_selection': ConnectError('error sending request for url "
        f"(http://localhost:{port}/search/?yql=select+*+from+adapter_registry+"
        "where+tenant_id+contains+%22adapters%3Adown%22+and+agent_type+contains+"
        "%22profile_selection%22"
    ), message
    assert type(raised.value.__cause__).__name__ == "ConnectError"
    assert module.models == []
