"""Router adapters publish to MinIO under their own tenant and run, and a run
in a fresh process reads the active adapter back by its URI. Real Phoenix,
real Vespa registry, real MinIO, tiny real GLiClass base."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import socket
import threading
import time
import uuid
from pathlib import Path

import pytest

from cogniverse_core.adapters import storage as adapter_storage
from cogniverse_core.adapters.storage import (
    S3StorageConfig,
    configure_adapter_storage_defaults,
    configured_adapter_storage_defaults,
)
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    ROUTER_SOURCES,
)
from cogniverse_finetuning.dataset.router_dataset import (
    routed_examples,
    router_training_split,
)
from cogniverse_finetuning.orchestrator import FinetuningOrchestrator
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
)
from tests.finetuning.integration.router_real import (
    QUERIES,
    router_config,
    seed_reviewed_decisions,
    settled_examples,
)
from tests.system.minio_test_manager import MinIOTestManager
from tests.utils.shipped_agents import SHIPPED_SOURCE_OF_AGENT
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

ADAPTER_FILES = [
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "router_labels.json",
]
RUN_NAME = re.compile(r"classifier_gateway_router_\d{8}_\d{6}_\d{6}")
LABELS = RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA))


@pytest.fixture(scope="module")
def minio():
    manager = MinIOTestManager()
    instance = manager.start(name_prefix="router-adapter-storage")
    try:
        yield instance
    finally:
        manager.stop()


@pytest.fixture
def adapter_bucket(minio):
    bucket = f"adapters-{uuid.uuid4().hex[:8]}"
    minio.boto3_client().create_bucket(Bucket=bucket)
    previous = configured_adapter_storage_defaults()
    configure_adapter_storage_defaults(
        S3StorageConfig(
            endpoint_url=minio.endpoint,
            access_key=minio.access_key,
            secret_key=minio.secret_key,
        )
    )
    try:
        yield bucket
    finally:
        configure_adapter_storage_defaults(previous)


def _keys(client, bucket: str, prefix: str = "") -> list[str]:
    paginator = client.get_paginator("list_objects_v2")
    return sorted(
        obj["Key"]
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", []) or []
    )


def _digests(client, bucket: str, prefix: str) -> dict[str, str]:
    return {
        key: hashlib.sha256(
            client.get_object(Bucket=bucket, Key=key)["Body"].read()
        ).hexdigest()
        for key in _keys(client, bucket, prefix)
    }


def _run_name(result) -> str:
    """The classifier trainer saves into ``<run directory>/adapter``; the run
    directory names the upload."""
    adapter = Path(result.adapter_path)
    assert adapter.name == "adapter"
    assert RUN_NAME.fullmatch(adapter.parent.name), adapter.parent.name
    return adapter.parent.name


def _published(bucket: str, tenant_id: str, result) -> list[str]:
    return [f"{tenant_id}/{_run_name(result)}/{f}" for f in ADAPTER_FILES]


async def _seeded_tenant(telemetry_manager, phoenix_container):
    tenant_id, project, provider = await seed_reviewed_decisions(
        telemetry_manager, phoenix_container
    )
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    return tenant_id, project, provider


def _orchestrator(provider, telemetry_manager, registry):
    return FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=telemetry_manager,
        registry=registry,
    )


def _config(tenant_id, project, base, tmp_path, bucket, output, **overrides):
    return router_config(
        tenant_id,
        project,
        base,
        tmp_path / output,
        adapter_storage_uri=f"s3://{bucket}",
        adapter_cache_dir=str(tmp_path / f"cache-{output}"),
        **overrides,
    )


async def _experiment_span(telemetry_manager, tenant_id, run_id):
    provider = telemetry_manager.get_provider(
        tenant_id=tenant_id, project_name="experiments"
    )
    project = telemetry_manager.config.get_project_name(tenant_id, "experiments")
    deadline = time.monotonic() + 60
    while True:
        spans = await provider.traces.get_all_spans(project=project)
        if spans is not None and not spans.empty and "name" in spans.columns:
            named = spans[spans["name"] == "experiment.gateway_router.classifier_lora"]
            rows = [
                row
                for _, row in named.iterrows()
                if row["attributes.experiment"]["run_id"] == run_id
            ]
            if rows or time.monotonic() > deadline:
                return rows
        elif time.monotonic() > deadline:
            return []
        await asyncio.sleep(0.5)


async def test_two_tenants_runs_publish_under_their_own_prefixes(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
):
    base = str(tiny_gliclass(tmp_path / "base"))
    results = {}
    for output in ("a", "b"):
        tenant_id, project, provider = await _seeded_tenant(
            telemetry_manager, phoenix_container
        )
        results[tenant_id] = await _orchestrator(
            provider, telemetry_manager, registry
        ).run(_config(tenant_id, project, base, tmp_path, adapter_bucket, output))

    client = minio.boto3_client()
    expected_keys = []
    for tenant_id, result in results.items():
        name = _run_name(result)
        assert result.adapter_uri == f"s3://{adapter_bucket}/{tenant_id}/{name}"
        assert registry.get_adapter(result.adapter_id).adapter_uri == (
            result.adapter_uri
        )
        expected_keys += _published(adapter_bucket, tenant_id, result)
    assert _keys(client, adapter_bucket) == sorted(expected_keys)

    tenant_id, result = next(iter(results.items()))
    row = registry.get_adapter(result.adapter_id)
    spans = await _experiment_span(telemetry_manager, tenant_id, row.experiment_run_id)
    assert len(spans) == 1
    assert spans[0]["attributes.promotion"] == {
        "decision": "promote",
        "candidate_accuracy": 1.0,
        "base_accuracy": 0.0,
        "wins": 5,
        "losses": 0,
        "p_value": 0.03125,
    }


async def test_concurrent_runs_for_two_tenants_never_share_objects(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
    monkeypatch,
):
    base = str(tiny_gliclass(tmp_path / "base"))
    tenants = [
        await _seeded_tenant(telemetry_manager, phoenix_container) for _ in range(2)
    ]
    barrier = threading.Barrier(2, timeout=120)
    uploads = []
    real_upload = adapter_storage.S3Storage.upload

    def upload_together(self, local_path, destination_uri):
        uploads.append(destination_uri)
        barrier.wait()
        return real_upload(self, local_path, destination_uri)

    monkeypatch.setattr(adapter_storage.S3Storage, "upload", upload_together)

    results = await asyncio.gather(
        *(
            _orchestrator(provider, telemetry_manager, registry).run(
                _config(tenant_id, project, base, tmp_path, adapter_bucket, output)
            )
            for (tenant_id, project, provider), output in zip(tenants, ("a", "b"))
        )
    )

    assert sorted(uploads) == sorted(r.adapter_uri for r in results)
    client = minio.boto3_client()
    published = [
        _published(adapter_bucket, tenant_id, result)
        for (tenant_id, _, _), result in zip(tenants, results)
    ]
    assert set(published[0]).isdisjoint(published[1])
    assert _keys(client, adapter_bucket) == sorted(published[0] + published[1])
    for result, keys in zip(results, published):
        uri = registry.get_adapter(result.adapter_id).adapter_uri
        prefix = uri.removeprefix(f"s3://{adapter_bucket}/") + "/"
        assert _keys(client, adapter_bucket, prefix) == keys


async def test_a_candidate_that_is_not_promoted_leaves_the_active_adapters_objects_unchanged(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
):
    tenant_id, project, provider = await _seeded_tenant(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    first = await _orchestrator(provider, telemetry_manager, registry).run(
        _config(tenant_id, project, base, tmp_path, adapter_bucket, "a")
    )
    assert first.promotion.decision == "promote"
    client = minio.boto3_client()
    first_prefix = f"{tenant_id}/{_run_name(first)}/"
    before = _digests(client, adapter_bucket, first_prefix)
    assert sorted(before) == _published(adapter_bucket, tenant_id, first)

    second = await _orchestrator(provider, telemetry_manager, registry).run(
        _config(tenant_id, project, base, tmp_path, adapter_bucket, "b", seed=14)
    )

    assert (
        second.promotion.decision,
        second.promotion.base_accuracy,
        second.promotion.active_accuracy,
    ) == ("keep", 0.0, 1.0)
    assert _digests(client, adapter_bucket, first_prefix) == before
    assert _keys(client, adapter_bucket) == sorted(
        _published(adapter_bucket, tenant_id, first)
        + _published(adapter_bucket, tenant_id, second)
    )
    assert {
        a.adapter_id: a.status
        for a in registry.list_adapters(tenant_id, agent_type="gateway_router")
    } == {first.adapter_id: "active", second.adapter_id: "inactive"}


async def test_a_new_pod_scores_the_active_adapter_from_its_uri(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
):
    tenant_id, project, provider = await _seeded_tenant(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    first = await _orchestrator(provider, telemetry_manager, registry).run(
        _config(tenant_id, project, base, tmp_path, adapter_bucket, "a")
    )
    assert first.promotion.decision == "promote"
    shutil.rmtree(first.adapter_path)

    config = _config(tenant_id, project, base, tmp_path, adapter_bucket, "b", seed=14)
    second = await _orchestrator(provider, telemetry_manager, registry).run(config)

    downloaded = Path(config.adapter_cache_dir) / _run_name(first)
    assert sorted(p.name for p in downloaded.iterdir()) == ADAPTER_FILES
    _, _, holdout = router_training_split(
        await routed_examples(
            provider, project, ROUTER_SOURCES, SHIPPED_SOURCE_OF_AGENT
        ),
        [],
        [],
        config.router_holdout_fraction,
        config.router_validation_fraction,
        config.seed,
    )
    predictions = ClassifierFinetuner.predict(
        base,
        str(downloaded),
        [e.query for e in holdout],
        LABELS.subset(config.router_sources),
    )
    accuracy = sum(
        max(p, key=p.get) == e.label for p, e in zip(predictions, holdout)
    ) / len(holdout)
    assert second.promotion.active_accuracy == accuracy == 1.0


async def test_minio_down_at_upload_registers_nothing(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    adapter_bucket,
):
    tenant_id, project, provider = await _seeded_tenant(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead = probe.getsockname()[1]
    probe.close()
    configure_adapter_storage_defaults(
        S3StorageConfig(
            endpoint_url=f"http://127.0.0.1:{dead}",
            access_key="unused",
            secret_key="unused",
        )
    )
    config = _config(tenant_id, project, base, tmp_path, adapter_bucket, "a")

    with pytest.raises(RuntimeError) as raised:
        await _orchestrator(provider, telemetry_manager, registry).run(config)

    publication = re.fullmatch(
        rf"Adapter publication for tenant={tenant_id} run=run_(\S+) failed",
        str(raised.value),
    )
    assert publication, str(raised.value)
    registration = raised.value.__cause__
    assert str(registration) == f"Failed to register adapter for tenant {tenant_id}"
    upload = re.fullmatch(
        rf"Failed to upload adapter for tenant {tenant_id} to "
        rf"s3://{adapter_bucket}/{tenant_id}/(\S+)",
        str(registration.__cause__),
    )
    assert upload, str(registration.__cause__)
    assert RUN_NAME.fullmatch(upload.group(1)), upload.group(1)
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []


async def test_an_unreadable_active_adapter_raises_naming_it(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
):
    tenant_id, project, provider = await _seeded_tenant(
        telemetry_manager, phoenix_container
    )
    base = str(tiny_gliclass(tmp_path / "base"))
    first = await _orchestrator(provider, telemetry_manager, registry).run(
        _config(tenant_id, project, base, tmp_path, adapter_bucket, "a")
    )
    assert first.promotion.decision == "promote"
    shutil.rmtree(first.adapter_path)
    client = minio.boto3_client()
    for key in _published(adapter_bucket, tenant_id, first):
        client.delete_object(Bucket=adapter_bucket, Key=key)

    with pytest.raises(RuntimeError) as raised:
        await _orchestrator(provider, telemetry_manager, registry).run(
            _config(tenant_id, project, base, tmp_path, adapter_bucket, "b", seed=14)
        )

    assert str(raised.value) == (
        f"gateway_router adapter {first.adapter_id} for tenant {tenant_id} "
        f"could not be read from {first.adapter_uri}"
    )
    assert {
        a.adapter_id: a.status
        for a in registry.list_adapters(tenant_id, agent_type="gateway_router")
    } == {first.adapter_id: "active"}
