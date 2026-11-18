"""The orchestrator trains, evaluates, registers and activates a GLiClass
router adapter from reviewed routing decisions in real Phoenix, with the
adapter registry on real Vespa and a tiny real GLiClass base."""

from __future__ import annotations

import asyncio
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cogniverse_finetuning.orchestrator import (
    FinetuningOrchestrator,
    OrchestrationConfig,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_foundation.telemetry.span_contract import (
    OP_ROUTING,
    read_span_id,
    read_span_io,
    record_span_io,
)
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = pytest.mark.integration

QUERIES = [
    "man lifting",
    "people shoveling",
    "yellow photos",
    "man shoveling",
    "people lifting",
    "yellow man",
    "lifting people",
    "shoveling man",
    "photos lifting",
    "man people",
    "yellow lifting",
    "people photos",
    "shoveling photos",
    "man yellow",
    "lifting shoveling",
    "people yellow",
    "photos man",
    "shoveling people",
    "yellow shoveling",
    "lifting man",
]


@pytest.fixture
def telemetry_manager(phoenix_container):
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    manager = TelemetryManager(
        TelemetryConfig(
            otlp_endpoint=phoenix_container["otlp_endpoint"],
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    yield manager
    manager.shutdown()


@pytest.fixture
def registry(shared_vespa):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    return AdapterRegistry(
        store=VespaAdapterStore(
            backend_url="http://localhost", backend_port=shared_vespa["http_port"]
        )
    )


async def _seed_reviewed_decisions(telemetry_manager, phoenix_container):
    """Twenty routing decisions to the audio agent, each approved. The tiny base
    puts video first for every one of these queries, so it scores 0 on them."""
    tenant_id = f"acme_router_{uuid.uuid4().hex[:8]}"
    project_name = "routing"
    project = f"cogniverse-{tenant_id}-{project_name}"
    for name in (project_name, "experiments"):
        telemetry_manager.register_project(
            tenant_id=tenant_id,
            project_name=name,
            otlp_endpoint=phoenix_container["grpc_endpoint"],
            http_endpoint=phoenix_container["http_endpoint"],
            use_sync_export=True,
        )
    for query in QUERIES:
        with telemetry_manager.span(
            name=SPAN_NAME_ROUTING, tenant_id=tenant_id, project_name=project_name
        ) as span:
            record_span_io(
                span,
                input_value=query,
                output={"chosen_agent": "audio_analysis_agent", "modality": "audio"},
                operation=OP_ROUTING,
            )
    telemetry_manager.force_flush(timeout_millis=10000)
    provider = telemetry_manager.get_provider(
        tenant_id=tenant_id, project_name=project_name
    )
    deadline = time.monotonic() + 60
    while True:
        end = datetime.now(timezone.utc)
        spans = await provider.traces.get_all_spans(
            project=project,
            start_time=end - timedelta(hours=1),
            end_time=end,
            filters={"name": SPAN_NAME_ROUTING},
        )
        if len(spans) == len(QUERIES) or time.monotonic() > deadline:
            break
        await asyncio.sleep(2)
    assert len(spans) == len(QUERIES)
    for _, row in spans.iterrows():
        await provider.annotations.add_annotation(
            span_id=read_span_id(row),
            name="routing_annotation",
            label="correct",
            score=0.9,
            metadata={"query": read_span_io(row)["input"]},
            project=project,
        )
    return tenant_id, project, provider


def _config(tenant_id, project, base, output_dir, **overrides):
    values = dict(
        tenant_id=tenant_id,
        project=project,
        model_type="classifier",
        agent_type="gateway_router",
        base_model=base,
        min_router_examples=len(QUERIES),
        router_holdout_fraction=0.25,
        epochs=6,
        batch_size=8,
        learning_rate=5e-3,
        head_learning_rate=5e-3,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        seed=13,
        device="cpu",
        generate_synthetic=False,
        output_dir=str(output_dir),
    )
    values.update(overrides)
    return OrchestrationConfig(**values)


async def _settled_examples(provider, project):
    from cogniverse_finetuning.dataset.router_dataset import routed_examples

    deadline = time.monotonic() + 60
    while True:
        examples = await routed_examples(provider, project, ("audio",))
        if len(examples) == len(QUERIES) or time.monotonic() > deadline:
            return examples
        await asyncio.sleep(2)


async def test_a_better_router_adapter_is_registered_and_activated(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await _settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    result = await orchestrator.run(_config(tenant_id, project, base, tmp_path / "out"))

    assert result.metrics["counts"] == {
        "real": 0,
        "annotated": len(QUERIES),
        "generated": 0,
        "open": 0,
    }
    assert (result.metrics["train_examples"], result.metrics["holdout_examples"]) == (
        15,
        5,
    )
    assert (
        result.promotion.decision,
        result.promotion.candidate_accuracy,
        result.promotion.base_accuracy,
        result.promotion.active_accuracy,
        result.promotion.wins,
        result.promotion.losses,
    ) == ("promote", 1.0, 0.0, None, 5, 0)
    active = registry.get_active_adapter(tenant_id, "gateway_router")
    assert (active.adapter_id, active.model_type, active.training_method) == (
        result.adapter_id,
        "classifier",
        "classifier_lora",
    )
    assert sorted(p.name for p in Path(result.adapter_path).iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "router_labels.json",
    ]


async def test_two_promotions_for_one_tenant_leave_exactly_one_active(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await _settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))

    def orchestrator():
        return FinetuningOrchestrator(
            telemetry_provider=provider,
            telemetry_manager=telemetry_manager,
            registry=registry,
        )

    first, second = await asyncio.gather(
        orchestrator().run(_config(tenant_id, project, base, tmp_path / "a")),
        orchestrator().run(_config(tenant_id, project, base, tmp_path / "b", seed=14)),
    )

    adapters = registry.list_adapters(tenant_id, agent_type="gateway_router")
    statuses = {a.adapter_id: a.status for a in adapters}
    assert set(statuses) == {first.adapter_id, second.adapter_id}
    assert sorted(statuses.values()) == ["active", "inactive"]
    assert registry.get_active_adapter(tenant_id, "gateway_router").adapter_id in {
        first.adapter_id,
        second.adapter_id,
    }


async def test_registry_down_at_activation_raises_and_activates_nothing(
    telemetry_manager,
    phoenix_container,
    shared_vespa,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await _settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))

    class ActivationDown(AdapterRegistry):
        def activate_adapter(self, adapter_id):
            probe = socket.socket()
            probe.bind(("127.0.0.1", 0))
            dead = probe.getsockname()[1]
            probe.close()
            AdapterRegistry(
                store=VespaAdapterStore(
                    backend_url="http://localhost", backend_port=dead
                )
            ).activate_adapter(adapter_id)

    flaky = ActivationDown(
        store=VespaAdapterStore(
            backend_url="http://localhost", backend_port=shared_vespa["http_port"]
        )
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider, telemetry_manager=telemetry_manager, registry=flaky
    )

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.run(_config(tenant_id, project, base, tmp_path / "out"))

    (registered,) = registry.list_adapters(tenant_id, agent_type="gateway_router")
    assert str(raised.value) == (
        f"Failed to activate gateway_router adapter {registered.adapter_id} "
        f"for tenant {tenant_id}"
    )
    assert registered.status == "inactive"
    assert registry.get_active_adapter(tenant_id, "gateway_router") is None


async def test_remote_backend_is_refused_for_classifier_training(
    telemetry_manager, tmp_path
):
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=None, telemetry_manager=telemetry_manager
    )

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            _config("acme:router", "p", "base", tmp_path, backend="remote")
        )

    assert str(raised.value) == (
        "classifier training runs on the local backend only, not 'remote'"
    )
