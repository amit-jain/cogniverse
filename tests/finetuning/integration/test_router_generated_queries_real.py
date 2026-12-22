"""A tenant below the router-example floor gets generated router queries
requested through approval, written by the served student LM.

Needs the student LM, which this directory's CI selection excludes, so the
file is local only; the router run's other real tests stay in CI."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter
from pathlib import Path

import pytest

from cogniverse_finetuning.orchestrator import (
    FinetuningOrchestrator,
)
from tests.finetuning.integration.router_real import (
    QUERIES,
    router_config,
    seed_reviewed_decisions,
    settled_examples,
)
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm, pytest.mark.local_only]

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
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container, queries=reviewed
    )
    assert len(
        await settled_examples(provider, project, expected=len(reviewed))
    ) == len(reviewed)
    profile_name = "video_embeddinggemma2_sv_chunk_30s"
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
                embedding_type="single_vector",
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
            router_config(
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
