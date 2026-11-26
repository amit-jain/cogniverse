"""Reviewed routing decisions in real Phoenix and the router run config the
router finetuning integration tests share."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timedelta, timezone

from cogniverse_finetuning.dataset.router_dataset import (
    routed_examples,
)
from cogniverse_finetuning.orchestrator import (
    OrchestrationConfig,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_foundation.telemetry.span_contract import (
    OP_ROUTING,
    read_span_id,
    read_span_io,
    record_span_io,
)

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


async def seed_reviewed_decisions(
    telemetry_manager,
    phoenix_container,
    chosen_agent="audio_analysis_agent",
    modality="audio",
    queries=QUERIES,
    project_name="routing",
    tenant_id=None,
):
    """One approved routing decision to ``chosen_agent`` per query, in the
    tenant's ``project_name`` project (its default project when None, where
    the runtime writes them). The tiny base puts video first for every one of
    these queries, so it scores 0 on them as audio decisions and 1 as video
    ones."""
    tenant_id = tenant_id or f"acme_router_{uuid.uuid4().hex[:8]}"
    return await seed_routing_reviews(
        telemetry_manager,
        phoenix_container,
        tenant_id,
        [(query, chosen_agent, modality) for query in queries],
        project_name,
    )


async def seed_routing_reviews(
    telemetry_manager,
    phoenix_container,
    tenant_id,
    decisions,
    project_name=None,
):
    """One approved routing decision per ``(query, chosen_agent, modality)``,
    in span order, in the tenant's ``project_name`` project (its default
    project when None). Returns ``(tenant_id, project, provider)``."""
    project = telemetry_manager.config.get_project_name(tenant_id, project_name)
    for name in (
        ("experiments",) if project_name is None else (project_name, "experiments")
    ):
        telemetry_manager.register_project(
            tenant_id=tenant_id,
            project_name=name,
            otlp_endpoint=phoenix_container["grpc_endpoint"],
            http_endpoint=phoenix_container["http_endpoint"],
            use_sync_export=True,
        )
    for query, chosen_agent, modality in decisions:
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
        if len(spans) == len(decisions) or time.monotonic() > deadline:
            break
        await asyncio.sleep(2)
    assert len(spans) == len(decisions)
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


def router_config(tenant_id, project, base, output_dir, **overrides):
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
        router_sources=["video", "audio"],
    )
    values.update(overrides)
    return OrchestrationConfig(**values)


async def settled_examples(provider, project, label="audio", expected=len(QUERIES)):

    deadline = time.monotonic() + 60
    while True:
        examples = await routed_examples(provider, project, (label,))
        if len(examples) == expected or time.monotonic() > deadline:
            return examples
        await asyncio.sleep(2)


async def register_router_adapter(registry, tenant_id, base, out_dir, label):
    """Register an inactive tiny router adapter for ``tenant_id`` trained to
    put every query in ``QUERIES`` under ``label``."""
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
