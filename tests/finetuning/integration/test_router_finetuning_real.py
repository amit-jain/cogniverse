"""The orchestrator trains, evaluates, registers and activates a GLiClass
router adapter from reviewed routing decisions in real Phoenix, with the
adapter registry on real Vespa and a tiny real GLiClass base."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import time
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INDEXES,
    ROUTER_INSTRUCTION,
)
from cogniverse_finetuning.dataset.router_dataset import (
    routed_examples,
    router_training_split,
)
from cogniverse_finetuning.evaluation.promotion import router_thresholds
from cogniverse_finetuning.orchestrator import (
    FinetuningOrchestrator,
    OrchestrationConfig,
)
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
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
VIDEO_SEGMENTS = [
    (
        "discus_meet.mp4",
        "An outdoor athletics meet seen through a wire mesh fence. A thrower in a "
        "blue vest spins twice inside the circle and releases a discus that lands "
        "far out on the grass while officials watch.",
    ),
    (
        "snow_driveway.mp4",
        "A man in a red parka shovels heavy snow off a suburban driveway at dusk, "
        "tossing each load onto a growing bank beside the garage.",
    ),
    (
        "barbell_gym.mp4",
        "In a crowded gym a woman with a ponytail lifts a loaded barbell from the "
        "floor to her hips, pauses, and lowers it slowly while a coach counts.",
    ),
    (
        "street_market.mp4",
        "Shoppers move between fruit stalls at a covered street market; a vendor "
        "weighs oranges on a hanging scale and hands a paper bag to a child.",
    ),
    (
        "harbour_boats.mp4",
        "Small fishing boats rock in a harbour at sunrise as two fishermen unload "
        "crates of fish onto the stone quay and gulls circle overhead.",
    ),
    (
        "kitchen_dough.mp4",
        "A baker kneads a large ball of dough on a floured wooden counter, folds "
        "it over itself, then shapes it into a round loaf and dusts it with flour.",
    ),
    (
        "skate_ramp.mp4",
        "A teenager on a skateboard drops into a concrete bowl at a skate park, "
        "carves around the rim and lands a jump while friends cheer from the edge.",
    ),
    (
        "garden_hedge.mp4",
        "An older man trims a tall hedge with electric clippers in a sunny back "
        "garden, stopping to sweep the cut leaves into a green bin.",
    ),
    (
        "rain_crossing.mp4",
        "Pedestrians with umbrellas wait at a busy city crossing in heavy rain, "
        "then hurry across as buses splash through puddles at the kerb.",
    ),
    (
        "dog_beach.mp4",
        "A black dog chases a tennis ball along a sandy beach, splashes into the "
        "shallow waves and runs back to drop it at its owner's feet.",
    ),
    (
        "piano_lesson.mp4",
        "A girl in a school uniform practises scales on an upright piano while her "
        "teacher sits beside her and points to the sheet music.",
    ),
    (
        "bike_repair.mp4",
        "A mechanic flips a mountain bike upside down on a workbench, removes the "
        "rear wheel and patches the inner tube with a small rubber square.",
    ),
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


async def _seed_reviewed_decisions(
    telemetry_manager,
    phoenix_container,
    chosen_agent="audio_analysis_agent",
    modality="audio",
    queries=QUERIES,
):
    """One approved routing decision to ``chosen_agent`` per query. The tiny
    base puts video first for every one of these queries, so it scores 0 on
    them as audio decisions and 1 as video ones."""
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
    for query in queries:
        with telemetry_manager.span(
            name=SPAN_NAME_ROUTING, tenant_id=tenant_id, project_name=project_name
        ) as span:
            record_span_io(
                span,
                input_value=query,
                output={"chosen_agent": chosen_agent, "modality": modality},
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
        if len(spans) == len(queries) or time.monotonic() > deadline:
            break
        await asyncio.sleep(2)
    assert len(spans) == len(queries)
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


async def _settled_examples(provider, project, label="audio", expected=len(QUERIES)):
    from cogniverse_finetuning.dataset.router_dataset import routed_examples

    deadline = time.monotonic() + 60
    while True:
        examples = await routed_examples(provider, project, (label,))
        if len(examples) == expected or time.monotonic() > deadline:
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
    config = _config(tenant_id, project, base, tmp_path / "out")

    result = await orchestrator.run(config)

    assert result.metrics["counts"] == {
        "real": 0,
        "annotated": len(QUERIES),
        "generated": 0,
        "open": 0,
    }
    assert (
        result.metrics["train_examples"],
        result.metrics["validation_examples"],
        result.metrics["holdout_examples"],
    ) == (12, 3, 5)
    _, _, holdout = router_training_split(
        await routed_examples(provider, project, ROUTER_INDEXES),
        [],
        [],
        config.router_holdout_fraction,
        config.router_validation_fraction,
        config.seed,
    )
    holdout_predictions = ClassifierFinetuner.predict(
        base,
        result.adapter_path,
        [e.query for e in holdout],
        RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)),
    )
    thresholds = asdict(
        router_thresholds(holdout_predictions, [e.label for e in holdout])
    )
    assert result.metrics["router_thresholds"] == thresholds
    assert {k: v for k, v in thresholds.items() if k != "bind"} == {
        "top2_floor": None,
        "holdout": 5,
        "bound": 5,
        "bound_right": 5,
        "top2": 0,
        "top2_right": 0,
    }
    assert thresholds["bind"] == min(max(p.values()) for p in holdout_predictions)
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
    assert active.metrics["router_thresholds"] == thresholds
    assert sorted(p.name for p in Path(result.adapter_path).iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "router_labels.json",
    ]


async def test_a_worse_router_adapter_is_registered_inactive_and_the_active_one_keeps_serving(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    approval_redis_url,
):
    from cogniverse_agents.approval.approval_storage import ApprovalStorageImpl
    from cogniverse_core.approval.interfaces import (
        ApprovalStatus,
        ReviewItem,
        approved_synthetic_dataset_name,
    )
    from cogniverse_core.common.router_vocabulary import (
        ROUTER_CRITERIA,
        ROUTER_INSTRUCTION,
    )
    from cogniverse_finetuning.dataset.router_dataset import RouterExample
    from cogniverse_finetuning.training.classifier_trainer import (
        ClassifierFinetuner,
        RouterLabels,
    )

    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container, "search_agent", "video"
    )
    assert len(await _settled_examples(provider, project, "video")) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))
    reviewed = [
        RouterExample(
            query=query,
            label="video",
            source="annotated",
            group=f"q{i}",
            style="phrase",
            origin=f"q{i}",
        )
        for i, query in enumerate(QUERIES)
    ]
    serving = await ClassifierFinetuner(base, str(tmp_path / "serving")).train(
        reviewed[:-4],
        RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)),
        {
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 5e-3,
            "head_learning_rate": 5e-3,
            "lora_r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "seed": 13,
            "device": "cpu",
        },
        reviewed[-4:],
    )
    serving_id = registry.register_adapter(
        tenant_id=tenant_id,
        name="gateway_router_serving",
        version="1.0.0",
        base_model=base,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=serving["adapter_path"],
        agent_type="gateway_router",
    )
    registry.activate_adapter(serving_id)
    storage = ApprovalStorageImpl(
        grpc_endpoint=phoenix_container["grpc_endpoint"],
        http_endpoint=phoenix_container["http_endpoint"],
        tenant_id=tenant_id,
        telemetry_manager=telemetry_manager,
        redis_url=approval_redis_url,
    )
    mislabeled = [
        ReviewItem(
            item_id=f"router_{i}",
            data={
                "query": query,
                "label": "audio",
                "kind": "short_phrase",
                "style": "phrase",
                "source_item_id": f"clip-{i}",
                "source_profile": "audio_clap_semantic",
            },
            confidence=1.0,
            metadata={"agent_type": "gateway_router"},
            status=ApprovalStatus.APPROVED,
            reviewed_at=datetime(2026, 11, 11, tzinfo=timezone.utc),
        )
        for i, query in enumerate(QUERIES)
    ]
    assert await storage.append_to_training_dataset(
        approved_synthetic_dataset_name(tenant_id), mislabeled
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    result = await orchestrator.run(_config(tenant_id, project, base, tmp_path / "out"))

    assert result.metrics["counts"] == {
        "real": 0,
        "annotated": len(QUERIES),
        "generated": len(QUERIES),
        "open": 0,
    }
    assert (
        result.promotion.decision,
        result.promotion.candidate_accuracy,
        result.promotion.base_accuracy,
        result.promotion.active_accuracy,
        result.promotion.wins,
        result.promotion.losses,
    ) == ("reject", 0.0, 1.0, 1.0, 0, 5)
    statuses = {
        a.adapter_id: a.status
        for a in registry.list_adapters(tenant_id, agent_type="gateway_router")
    }
    assert statuses == {serving_id: "active", result.adapter_id: "inactive"}
    assert registry.get_active_adapter(tenant_id, "gateway_router").adapter_id == (
        serving_id
    )


@pytest.mark.requires_lm
async def test_below_the_floor_generated_examples_are_requested_through_approval(
    telemetry_manager,
    phoenix_container,
    shared_vespa,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    approval_redis_url,
    dspy_test_lm,
):
    from cogniverse_agents.approval.approval_storage import ApprovalStorageImpl
    from cogniverse_agents.approval.human_approval_agent import HumanApprovalAgent
    from cogniverse_core.registries.schema_registry import SchemaRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_finetuning.orchestrator import _load_approved_synthetic_examples
    from cogniverse_foundation.config.unified_config import (
        BackendConfig,
        BackendProfileConfig,
    )
    from cogniverse_synthetic.approval.confidence_extractor import (
        SyntheticDataConfidenceExtractor,
    )
    from cogniverse_synthetic.service import SyntheticDataService
    from cogniverse_vespa._vespa_factory import make_vespa_app
    from cogniverse_vespa.backend import VespaBackend
    from tests.utils.synthetic_config import video_synthetic_generator_config
    from tests.utils.vespa_test_helpers import (
        deploy_tenant_schema,
        make_config_manager,
    )

    reviewed = QUERIES[:10]
    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container, queries=reviewed
    )
    assert len(
        await _settled_examples(provider, project, expected=len(reviewed))
    ) == len(reviewed)
    profile_name = "video_colpali_smol500_mv_frame"
    config_manager = make_config_manager(shared_vespa)
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    backend_config = BackendConfig(
        backend_type="vespa",
        url="http://localhost",
        port=shared_vespa["http_port"],
        tenant_id=tenant_id,
        profiles={
            profile_name: BackendProfileConfig(
                profile_name=profile_name,
                type="video",
                schema_name=profile_name,
                embedding_type="multi_vector",
            )
        },
    )
    schema = deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant_id,
        base_schema_name=profile_name,
        config_manager=config_manager,
    )
    backend = VespaBackend(
        backend_config=backend_config,
        schema_loader=schema_loader,
        config_manager=config_manager,
    )
    backend.initialize({"tenant_id": tenant_id})
    schema_registry = SchemaRegistry(
        config_manager=config_manager, backend=backend, schema_loader=schema_loader
    )
    backend.schema_registry = schema_registry
    backend.schema_manager._schema_registry = schema_registry
    feeder = make_vespa_app(url="http://localhost", port=shared_vespa["http_port"])
    for i, (title, description) in enumerate(VIDEO_SEGMENTS):
        fed = feeder.feed_data_point(
            schema=schema,
            data_id=f"router-floor-{i}",
            fields={
                "video_id": f"router-floor-{i}",
                "video_title": title,
                "source_url": f"http://example.test/{title}",
                "segment_id": 0,
                "segment_description": description,
                "start_time": 0.0,
                "end_time": 12.0,
            },
        )
        assert fed.is_successful(), fed.json
    deadline = time.monotonic() + 30
    while True:
        indexed = backend.query_metadata_documents(
            schema=profile_name,
            yql=f"select * from sources {profile_name} where true limit 50",
            hits=50,
            tenant_id=tenant_id,
        )
        if len(indexed) == len(VIDEO_SEGMENTS) or time.monotonic() > deadline:
            break
        await asyncio.sleep(0.5)
    assert sorted(doc["video_id"] for doc in indexed) == sorted(
        f"router-floor-{i}" for i in range(len(VIDEO_SEGMENTS))
    )
    storage = ApprovalStorageImpl(
        grpc_endpoint=phoenix_container["grpc_endpoint"],
        http_endpoint=phoenix_container["http_endpoint"],
        tenant_id=tenant_id,
        telemetry_manager=telemetry_manager,
        redis_url=approval_redis_url,
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
        synthetic_service=SyntheticDataService(
            backend_resolver=lambda: backend,
            generator_config=video_synthetic_generator_config(tenant_id),
            backend_config=backend_config,
            agents_config=json.loads(Path("configs/config.json").read_text())["agents"],
        ),
        approval_agent=HumanApprovalAgent(
            confidence_extractor=SyntheticDataConfidenceExtractor(),
            confidence_threshold=0.85,
            storage=storage,
        ),
    )

    try:
        result = await orchestrator.run(
            _config(
                tenant_id,
                project,
                base=str(tiny_gliclass(tmp_path / "base")),
                output_dir=tmp_path / "out",
                min_router_examples=50,
                generate_synthetic=True,
            )
        )
    finally:
        backend.close()

    assert (
        result.metrics["generated_requested"],
        result.synthetic_approval_count,
        result.metrics["counts"],
        result.metrics["train_examples"],
        result.metrics["validation_examples"],
        result.metrics["holdout_examples"],
    ) == (
        40,
        40,
        {"real": 0, "annotated": 10, "generated": 40, "open": 0},
        45,
        2,
        3,
    )
    (batch,) = await storage.get_batches()
    assert re.fullmatch(r"synthetic_gateway_router_[0-9a-f]{24}", batch.batch_id)
    assert (
        batch.context["requested_count"],
        batch.context["optimizer"],
        len(batch.items),
    ) == (40, "router_queries", 40)
    rows = await _load_approved_synthetic_examples(
        provider, tenant_id=tenant_id, agent_type="gateway_router"
    )
    assert Counter(row["label"] for row in rows) == {"video": 40}
    assert {row["source_item_id"] for row in rows} <= {
        f"router-floor-{i}" for i in range(len(VIDEO_SEGMENTS))
    }
    assert sorted(row["query"] for row in rows) == sorted(
        item.data["query"] for item in batch.items
    )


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


async def _register_router_adapter(registry, tenant_id, base, out_dir, label):
    from cogniverse_core.common.router_vocabulary import (
        ROUTER_CRITERIA,
        ROUTER_INSTRUCTION,
    )
    from cogniverse_finetuning.dataset.router_dataset import RouterExample
    from cogniverse_finetuning.training.classifier_trainer import (
        ClassifierFinetuner,
        RouterLabels,
    )

    examples = [
        RouterExample(
            query=query,
            label=label,
            source="open",
            group=f"q{i}",
            style="phrase",
            origin=f"q{i}",
        )
        for i, query in enumerate(QUERIES)
    ]
    trained = await ClassifierFinetuner(base, str(out_dir)).train(
        examples[:-4],
        RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)),
        {
            "epochs": 6,
            "batch_size": 8,
            "learning_rate": 5e-3,
            "head_learning_rate": 5e-3,
            "lora_r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "seed": 13,
            "device": "cpu",
        },
        examples[-4:],
    )
    return registry.register_adapter(
        tenant_id=tenant_id,
        name="classifier_lora_gateway_router",
        version="1.0.0",
        base_model=base,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=trained["adapter_path"],
        agent_type="gateway_router",
    )


async def test_a_tenant_run_starts_from_the_shared_adapter_and_records_it(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await _settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))
    shared_id = await _register_router_adapter(
        registry, SYSTEM_TENANT_ID, base, tmp_path / "shared", "audio"
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    result = await orchestrator.run(
        _config(
            tenant_id,
            project,
            base,
            tmp_path / "out",
            shared_adapter_id=shared_id,
            epochs=0,
        )
    )

    # No training steps: the candidate is what the run started from, so it
    # scores the shared adapter's 1.0, not the base's 0.0.
    assert (
        result.promotion.decision,
        result.promotion.candidate_accuracy,
        result.promotion.base_accuracy,
        result.promotion.active_accuracy,
    ) == ("keep", 1.0, 1.0, None)
    assert result.metrics["shared_adapter_id"] == shared_id
    assert registry.get_adapter(result.adapter_id).metrics["shared_adapter_id"] == (
        shared_id
    )
    assert registry.get_active_adapter(tenant_id, "gateway_router") is None


async def test_a_shared_adapter_outside_the_system_tenant_is_refused(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    other_tenant = f"acme_other_{uuid.uuid4().hex[:8]}"
    foreign_id = await _register_router_adapter(
        registry, other_tenant, base, tmp_path / "foreign", "audio"
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    with pytest.raises(ValueError) as foreign:
        await orchestrator.run(
            _config(
                tenant_id, project, base, tmp_path / "a", shared_adapter_id=foreign_id
            )
        )
    with pytest.raises(ValueError) as missing:
        await orchestrator.run(
            _config(tenant_id, project, base, tmp_path / "b", shared_adapter_id="nope")
        )

    assert str(foreign.value) == (
        f"shared adapter {foreign_id} belongs to {other_tenant}/gateway_router, "
        "not __system__/gateway_router"
    )
    assert str(missing.value) == "shared adapter nope is not in the registry"
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []


def _small_open_manifest(tmp_path, **overrides):
    from dataclasses import asdict

    from cogniverse_finetuning.dataset.open_router_corpus import (
        read_open_router_manifest,
    )

    sources = {s.name: s for s in read_open_router_manifest()}
    path = tmp_path / "open_manifest.json"
    path.write_text(
        json.dumps(
            {
                "sources": [
                    {**asdict(sources[name]), "limit": 12, **overrides}
                    for name in ("nextqa", "gqa", "vidore_v2_economics")
                ]
            }
        )
    )
    return path


def _system_orchestrator(telemetry_manager, phoenix_container, registry):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    telemetry_manager.register_project(
        tenant_id=SYSTEM_TENANT_ID,
        project_name="experiments",
        otlp_endpoint=phoenix_container["grpc_endpoint"],
        http_endpoint=phoenix_container["http_endpoint"],
        use_sync_export=True,
    )
    return FinetuningOrchestrator(
        telemetry_provider=telemetry_manager.get_provider(
            tenant_id=SYSTEM_TENANT_ID, project_name="experiments"
        ),
        telemetry_manager=telemetry_manager,
        registry=registry,
    )


async def test_the_shared_adapter_trains_on_open_examples_only(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    from cogniverse_finetuning.dataset.open_router_corpus import (
        load_open_router_corpus,
    )
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    manifest = _small_open_manifest(tmp_path)
    cache = str(tmp_path / "open_cache")
    expected = load_open_router_corpus(manifest, cache)
    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)

    result = await orchestrator.run(
        _config(
            SYSTEM_TENANT_ID,
            "cogniverse-__system__-routing",
            str(tiny_gliclass(tmp_path / "base")),
            tmp_path / "out",
            min_router_examples=30,
            open_corpus_manifest=str(manifest),
            open_corpus_cache_dir=cache,
        )
    )

    assert sorted({e.label for e in expected}) == ["document", "image", "video"]
    assert result.metrics["counts"] == {
        "real": 0,
        "annotated": 0,
        "generated": 0,
        "open": len(expected),
    }
    assert (
        result.metrics["train_examples"]
        + result.metrics["validation_examples"]
        + result.metrics["holdout_examples"]
    ) == len(expected)
    registered = registry.get_adapter(result.adapter_id)
    assert (
        registered.tenant_id,
        registered.agent_type,
        registered.model_type,
        registered.status,
    ) == (
        SYSTEM_TENANT_ID,
        "gateway_router",
        "classifier",
        "active" if result.promotion.decision == "promote" else "inactive",
    )


async def test_a_shared_run_with_an_unreachable_source_raises_and_registers_nothing(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    missing = "0" * 40
    manifest = _small_open_manifest(tmp_path, revision=missing)
    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)}

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.run(
            _config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                str(tiny_gliclass(tmp_path / "base")),
                tmp_path / "out",
                open_corpus_manifest=str(manifest),
                open_corpus_cache_dir=str(tmp_path / "open_cache"),
            )
        )

    assert str(raised.value) == (
        f"could not fetch open router source nextqa (lmms-eval/NExTQA@{missing} "
        "OE/train-00000-of-00001.parquet)"
    )
    assert {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)} == before


async def test_the_shared_adapter_does_not_start_from_another_shared_adapter(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            _config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                "base",
                tmp_path / "out",
                shared_adapter_id="any",
            )
        )

    assert str(raised.value) == (
        "the __system__ router adapter trains from the base model; "
        "shared_adapter_id is for tenant runs"
    )


async def test_below_the_floor_without_generation_raises_with_the_counts(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    tenant_id, project, provider = await _seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await _settled_examples(provider, project)) == len(QUERIES)
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            _config(
                tenant_id, project, "base", tmp_path / "out", min_router_examples=50
            )
        )

    assert str(raised.value) == (
        f"gateway_router training for {tenant_id} has 20 reviewed, 0 generated "
        "and 0 open examples, below min_router_examples=50"
    )
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []
