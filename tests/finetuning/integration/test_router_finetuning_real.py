"""The orchestrator trains, evaluates, registers and activates a GLiClass
router adapter from reviewed routing decisions in real Phoenix, with the
adapter registry on real Vespa and a tiny real GLiClass base."""

from __future__ import annotations

import asyncio
import json
import socket
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pytest

from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    ROUTER_SOURCES,
)
from cogniverse_finetuning.dataset.router_dataset import (
    routed_examples,
    router_training_split,
)
from cogniverse_finetuning.evaluation.promotion import router_thresholds
from cogniverse_finetuning.orchestrator import (
    FinetuningOrchestrator,
)
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
)
from tests.finetuning.integration.router_real import (
    QUERIES,
    register_router_adapter,
    router_config,
    seed_reviewed_decisions,
    settled_examples,
)
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = pytest.mark.integration


async def test_a_better_router_adapter_is_registered_and_activated(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )
    config = router_config(tenant_id, project, base, tmp_path / "out")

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
        await routed_examples(provider, project, ROUTER_SOURCES),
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
        RouterLabels(
            instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)
        ).subset(["video", "audio"]),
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
    assert (
        result.metrics["router_sources"],
        result.metrics["holdout_accuracy_by_source"],
        [list(p) for p in holdout_predictions],
    ) == (["video", "audio"], {"audio": 1.0}, [["video", "audio"]] * 5)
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

    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container, "search_agent", "video"
    )
    assert len(await settled_examples(provider, project, "video")) == len(QUERIES)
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

    result = await orchestrator.run(
        router_config(tenant_id, project, base, tmp_path / "out")
    )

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


async def test_two_promotions_for_one_tenant_leave_exactly_one_active(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))

    def orchestrator():
        return FinetuningOrchestrator(
            telemetry_provider=provider,
            telemetry_manager=telemetry_manager,
            registry=registry,
        )

    first, second = await asyncio.gather(
        orchestrator().run(router_config(tenant_id, project, base, tmp_path / "a")),
        orchestrator().run(
            router_config(tenant_id, project, base, tmp_path / "b", seed=14)
        ),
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

    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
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
        await orchestrator.run(
            router_config(tenant_id, project, base, tmp_path / "out")
        )

    (registered,) = registry.list_adapters(tenant_id, agent_type="gateway_router")
    assert str(raised.value) == (
        f"Failed to activate gateway_router adapter {registered.adapter_id} "
        f"for tenant {tenant_id}"
    )
    assert registered.status == "inactive"
    assert registry.get_active_adapter(tenant_id, "gateway_router") is None


async def test_a_tenant_with_one_source_is_refused_router_training(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                tenant_id, project, "base", tmp_path / "out", router_sources=["audio"]
            )
        )

    assert str(raised.value) == (
        f"gateway_router training for {tenant_id} needs two or more sources to "
        "route between, it serves ['audio']"
    )
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []
    assert not (tmp_path / "out").exists()


async def test_remote_backend_is_refused_for_classifier_training(
    telemetry_manager, tmp_path
):
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=None, telemetry_manager=telemetry_manager
    )

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config("acme:router", "p", "base", tmp_path, backend="remote")
        )

    assert str(raised.value) == (
        "classifier training runs on the local backend only, not 'remote'"
    )


async def test_a_tenant_run_starts_from_the_shared_adapter_and_records_it(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    base = str(tiny_gliclass(tmp_path / "base"))
    shared_id = await register_router_adapter(
        registry, SYSTEM_TENANT_ID, base, tmp_path / "shared", "audio"
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    result = await orchestrator.run(
        router_config(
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
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    other_tenant = f"acme_other_{uuid.uuid4().hex[:8]}"
    foreign_id = await register_router_adapter(
        registry, other_tenant, base, tmp_path / "foreign", "audio"
    )
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    with pytest.raises(ValueError) as foreign:
        await orchestrator.run(
            router_config(
                tenant_id, project, base, tmp_path / "a", shared_adapter_id=foreign_id
            )
        )
    with pytest.raises(ValueError) as missing:
        await orchestrator.run(
            router_config(
                tenant_id, project, base, tmp_path / "b", shared_adapter_id="nope"
            )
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
    system_adapter,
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
        router_config(
            SYSTEM_TENANT_ID,
            "cogniverse-__system__-routing",
            str(tiny_gliclass(tmp_path / "base")),
            tmp_path / "out",
            min_router_examples=30,
            open_corpus_manifest=str(manifest),
            open_corpus_cache_dir=cache,
        )
    )
    system_adapter.append(result.adapter_id)

    assert sorted({e.label for e in expected}) == ["document", "image", "video"]
    gate = result.metrics["router_gate"]
    assert {s: c["questions"] for s, c in gate["by_source"].items()} == (
        dict.fromkeys(ROUTER_CRITERIA, 20)
    )
    assert (gate["reference"], result.promotion.gate_passed) == ("base", gate["passed"])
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
            router_config(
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


async def test_the_shared_adapter_trains_from_the_mirror_it_is_given(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    corpus_mirror,
    system_adapter,
):
    from cogniverse_finetuning.dataset.open_router_corpus import (
        load_open_router_corpus,
        write_open_router_mirror,
    )
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    _bucket, root = corpus_mirror
    manifest = _small_open_manifest(tmp_path)
    hub = str(tmp_path / "hub")
    expected = load_open_router_corpus(manifest, hub)
    mirrored = write_open_router_mirror(root, manifest, hub)
    cache = tmp_path / "open_cache"
    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)

    result = await orchestrator.run(
        router_config(
            SYSTEM_TENANT_ID,
            "cogniverse-__system__-routing",
            str(tiny_gliclass(tmp_path / "base")),
            tmp_path / "out",
            min_router_examples=30,
            open_corpus_manifest=str(manifest),
            open_corpus_cache_dir=str(cache),
            open_corpus_uri=root,
        )
    )
    system_adapter.append(result.adapter_id)

    assert mirrored == {
        "nextqa": "uploaded",
        "gqa": "uploaded",
        "vidore_v2_economics": "uploaded",
    }
    assert result.metrics["counts"] == {
        "real": 0,
        "annotated": 0,
        "generated": 0,
        "open": len(expected),
    }
    assert sorted(path.name for path in cache.iterdir()) == ["mirror"]


async def test_a_shared_run_from_a_mirror_missing_a_source_raises_and_registers_nothing(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    corpus_mirror,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    bucket, root = corpus_mirror
    manifest = _small_open_manifest(tmp_path)
    nextqa = json.loads(manifest.read_text())["sources"][0]
    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)}

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.run(
            router_config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                str(tiny_gliclass(tmp_path / "base")),
                tmp_path / "out",
                open_corpus_manifest=str(manifest),
                open_corpus_cache_dir=str(tmp_path / "open_cache"),
                open_corpus_uri=root,
            )
        )

    assert (str(raised.value), str(raised.value.__cause__)) == (
        f"could not fetch open router source nextqa "
        f"(lmms-eval/NExTQA@{nextqa['revision']} OE/train-00000-of-00001.parquet)",
        f"Source adapter not found: s3://{bucket}/open-router-corpus/"
        f"lmms-eval/NExTQA/{nextqa['revision']}/OE/train-00000-of-00001.parquet",
    )
    assert {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)} == before


async def test_the_shared_adapter_does_not_start_from_another_shared_adapter(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    orchestrator = _system_orchestrator(telemetry_manager, phoenix_container, registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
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
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                tenant_id, project, "base", tmp_path / "out", min_router_examples=50
            )
        )

    assert str(raised.value) == (
        f"gateway_router training for {tenant_id} has 20 reviewed, 0 generated "
        "and 0 open examples, below min_router_examples=50"
    )
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []


SUBJECTS = ("man", "people", "a", "t")
TINY_WORDS = {
    "video": ("lifting", "shoveling", "motion", "actions", "events", "recordings"),
    "image": ("photos", "yellow", "pictures", "still", "images", "single"),
    "audio": ("audio", "sound", "music", "speech"),
}


def _two_word(source):
    return [f"{s} {w}" for s in SUBJECTS for w in TINY_WORDS[source]]


def _three_word(source):
    words = TINY_WORDS[source]
    return [f"{s} {a} {b}" for s in SUBJECTS for a in words for b in words if a != b]


def _gate_file(tmp_path, source):
    """The first 20 three-word ``source`` questions; no adapter here trains
    on them."""
    path = tmp_path / f"gate_{source}.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {"source": source, "query": q} for q in _three_word(source)[:20]
                ]
            }
        )
    )
    return path


def _gate_thresholds(base, adapter_dir, gate_path):
    """The thresholds the adapter's own answers to the gate questions give."""
    from cogniverse_finetuning.dataset.router_dataset import read_router_gate
    from cogniverse_finetuning.orchestrator import router_gate_predictions

    gate = read_router_gate(gate_path)
    predictions = router_gate_predictions(
        base,
        adapter_dir,
        gate,
        RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)),
        "cpu",
    )
    return predictions, asdict(router_thresholds(predictions, [q.source for q in gate]))


def _tiny_open_mirror(tmp_path, minio, corpus_mirror):
    """A mirrored open corpus of 44 tiny-vocabulary video queries, one group
    each, and its manifest; it holds no audio."""
    from cogniverse_finetuning.dataset.open_router_corpus import (
        OpenRouterSource,
        file_sha256,
        mirror_uri,
    )

    bucket, root = corpus_mirror
    entries = []
    for label in ("video",):
        local = tmp_path / f"{label}.jsonl"
        local.write_text(
            "".join(
                json.dumps({"id": f"{label}{i}", "question": q}) + "\n"
                for i, q in enumerate(_two_word(label) + _three_word(label)[20:40])
            )
        )
        entry = {
            "name": f"tiny_{label}",
            "hf_id": "cogniverse-tests/tiny-router",
            "revision": "1" * 40,
            "license": "mit",
            "label": label,
            "file": f"{label}.jsonl",
            "sha256": file_sha256(str(local)),
            "text_field": "question",
            "group_field": "id",
            "limit": 44,
        }
        key = mirror_uri(root, OpenRouterSource(**entry)).removeprefix(
            f"s3://{bucket}/"
        )
        minio.boto3_client().upload_file(str(local), bucket, key)
        entries.append(entry)
    manifest = tmp_path / "tiny_manifest.json"
    manifest.write_text(json.dumps({"sources": entries}))
    return manifest, root


async def _active_system_router(registry, base, out_dir, system_adapter):
    """An active ``__system__`` adapter trained to put every tiny query
    under audio: right on audio questions, wrong on video ones."""
    from cogniverse_finetuning.dataset.router_dataset import RouterExample
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    rows = [
        (q, "audio")
        for q in _two_word("audio") + _two_word("video") + _two_word("image")
    ]
    examples = [
        RouterExample(
            query=q,
            label=label,
            source="open",
            group=f"q{i}",
            style="phrase",
            origin="",
        )
        for i, (q, label) in enumerate(rows)
    ]
    trained = await ClassifierFinetuner(base, str(out_dir)).train(
        examples[1::2],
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
        examples[::2],
    )
    adapter_id = registry.register_adapter(
        tenant_id=SYSTEM_TENANT_ID,
        name="classifier_lora_gateway_router",
        version="1.0.0",
        base_model=base,
        model_type="classifier",
        training_method="classifier_lora",
        adapter_path=trained["adapter_path"],
        agent_type="gateway_router",
    )
    system_adapter.append(adapter_id)
    registry.activate_adapter(adapter_id)
    return adapter_id, trained["adapter_path"]


def _gate_counts(base, adapter_dir, gate_path):
    from cogniverse_finetuning.dataset.router_dataset import read_router_gate
    from cogniverse_finetuning.orchestrator import (
        router_gate_predictions,
        router_gate_right,
    )

    gate = read_router_gate(gate_path)
    return sum(
        router_gate_right(
            router_gate_predictions(
                base,
                adapter_dir,
                gate,
                RouterLabels(
                    instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)
                ),
                "cpu",
            ),
            gate,
        )
    )


async def _gated_system_run(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    minio,
    corpus_mirror,
    system_adapter,
    gate_source,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    base = str(tiny_gliclass(tmp_path / "base"))
    active_id, active_dir = await _active_system_router(
        registry, base, tmp_path / "active", system_adapter
    )
    manifest, root = _tiny_open_mirror(tmp_path, minio, corpus_mirror)
    gate = _gate_file(tmp_path, gate_source)
    result = await _system_orchestrator(
        telemetry_manager, phoenix_container, registry
    ).run(
        router_config(
            SYSTEM_TENANT_ID,
            "cogniverse-__system__-routing",
            base,
            tmp_path / "out",
            min_router_examples=30,
            open_corpus_manifest=str(manifest),
            open_corpus_cache_dir=str(tmp_path / "open_cache"),
            open_corpus_uri=root,
            router_gate_questions=str(gate),
        )
    )
    system_adapter.append(result.adapter_id)
    return base, active_id, active_dir, gate, result


async def test_a_shared_candidate_losing_a_source_on_the_gate_is_kept(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    system_adapter,
):
    """The open corpus holds no image, so its holdout cannot see the
    candidate drop image questions out of its top two sources, where the
    active adapter has them; the gate does, and the active adapter keeps
    serving."""
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    base, active_id, active_dir, gate, result = await _gated_system_run(
        telemetry_manager,
        phoenix_container,
        registry,
        tmp_path,
        minio,
        corpus_mirror,
        system_adapter,
        "image",
    )

    active_right = _gate_counts(base, active_dir, gate)
    candidate_right = _gate_counts(base, result.adapter_path, gate)
    assert result.metrics["router_gate"] == {
        "passed": False,
        "reference": "active",
        "by_source": {
            "image": {
                "questions": 20,
                "active": active_right,
                "candidate": candidate_right,
            }
        },
    }
    assert (active_right, candidate_right) == (20, 0)
    _, thresholds = _gate_thresholds(base, result.adapter_path, gate)
    assert result.metrics["router_thresholds"] == thresholds
    assert thresholds == {
        "bind": None,
        "top2_floor": None,
        "holdout": 20,
        "bound": 0,
        "bound_right": 0,
        "top2": 0,
        "top2_right": 0,
    }
    assert result.metrics["holdout_examples"] == 11
    assert asdict(result.promotion) == {
        "decision": "keep",
        "candidate_accuracy": 1.0,
        "base_accuracy": 5 / 11,
        "active_accuracy": 0.0,
        "wins": 6,
        "losses": 0,
        "p_value": 0.5**6,
        "gate_passed": False,
    }
    assert registry.get_active_adapter(
        SYSTEM_TENANT_ID, "gateway_router"
    ).adapter_id == (active_id)
    assert registry.get_adapter(result.adapter_id).status == "inactive"


async def test_a_shared_candidate_winning_the_holdout_and_the_gate_is_promoted(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    system_adapter,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    base, active_id, active_dir, gate, result = await _gated_system_run(
        telemetry_manager,
        phoenix_container,
        registry,
        tmp_path,
        minio,
        corpus_mirror,
        system_adapter,
        "video",
    )

    active_right = _gate_counts(base, active_dir, gate)
    candidate_right = _gate_counts(base, result.adapter_path, gate)
    assert result.metrics["router_gate"] == {
        "passed": True,
        "reference": "active",
        "by_source": {
            "video": {
                "questions": 20,
                "active": active_right,
                "candidate": candidate_right,
            }
        },
    }
    assert (active_right, candidate_right) == (0, 20)
    predictions, thresholds = _gate_thresholds(base, result.adapter_path, gate)
    assert result.metrics["router_thresholds"] == thresholds
    assert {k: v for k, v in thresholds.items() if k != "bind"} == {
        "top2_floor": None,
        "holdout": 20,
        "bound": 20,
        "bound_right": 20,
        "top2": 0,
        "top2_right": 0,
    }
    assert thresholds["bind"] == min(max(p.values()) for p in predictions)
    assert asdict(result.promotion) == {
        "decision": "promote",
        "candidate_accuracy": 1.0,
        "base_accuracy": 5 / 11,
        "active_accuracy": 0.0,
        "wins": 6,
        "losses": 0,
        "p_value": 0.5**6,
        "gate_passed": True,
    }
    assert registry.get_active_adapter(
        SYSTEM_TENANT_ID, "gateway_router"
    ).adapter_id == (result.adapter_id)
    assert registry.get_adapter(active_id).status == "inactive"


@pytest.mark.parametrize("content", [None, "{not json"], ids=["missing", "not-json"])
async def test_an_unreadable_gate_file_fails_the_shared_run_before_training(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    system_adapter,
    content,
):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    gate = tmp_path / "gate.json"
    if content is not None:
        gate.write_text(content)
    before = {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)}

    with pytest.raises(ValueError) as raised:
        await _system_orchestrator(telemetry_manager, phoenix_container, registry).run(
            router_config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                "base",
                tmp_path / "out",
                open_corpus_cache_dir=str(tmp_path / "open_cache"),
                router_gate_questions=str(gate),
            )
        )

    assert str(raised.value) == f"router gate questions {gate} could not be read"
    assert sorted(p.name for p in tmp_path.iterdir()) == (
        ["gate.json"] if content is not None else []
    )
    assert {a.adapter_id for a in registry.list_adapters(SYSTEM_TENANT_ID)} == before


async def test_concurrent_gate_scorings_of_one_adapter_agree(
    registry, tmp_path, gliclass_loaded_from_checkpoint, system_adapter
):
    import threading

    from cogniverse_finetuning.dataset.router_dataset import read_router_gate
    from cogniverse_finetuning.orchestrator import router_gate_predictions

    base = str(tiny_gliclass(tmp_path / "base"))
    _, adapter_dir = await _active_system_router(
        registry, base, tmp_path / "active", system_adapter
    )
    gate = read_router_gate(_gate_file(tmp_path, "audio")) + read_router_gate(
        _gate_file(tmp_path, "video")
    )
    labels = RouterLabels(
        instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)
    )
    alone = router_gate_predictions(base, adapter_dir, gate, labels, "cpu")
    barrier = threading.Barrier(2, timeout=120)
    scored, errors = [], []

    def score():
        barrier.wait()
        try:
            scored.append(
                router_gate_predictions(base, adapter_dir, gate, labels, "cpu")
            )
        except Exception as error:
            errors.append(repr(error))

    threads = [threading.Thread(target=score) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert scored == [alone, alone]
    assert [max(p, key=p.get) for p in alone] == ["audio"] * 40
