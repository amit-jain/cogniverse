"""``optimization_cli --mode router-adapter``'s worker trains a tenant's
router adapter from the reviewed decisions in its default project, publishes
it to MinIO, registers it and reports the outcome. Real Phoenix, real Vespa
config store and adapter registry, real approval Redis, real MinIO, tiny real
GLiClass base."""

from __future__ import annotations

import json
import re
import socket
import uuid
from pathlib import Path

import pytest

from cogniverse_agents.gateway_agent import served_sources
from cogniverse_core.adapters.storage import (
    S3StorageConfig,
    configure_adapter_storage_defaults,
    configured_adapter_storage_defaults,
)
from cogniverse_foundation.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    canonical_tenant_id,
)
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_runtime.optimization_cli import run_router_adapter_training
from cogniverse_runtime.optimization_options import RouterAdapterRunOptions
from tests.finetuning.integration.router_real import (
    QUERIES,
    register_router_adapter,
    seed_reviewed_decisions,
    settled_examples,
)
from tests.system.minio_test_manager import MinIOTestManager
from tests.utils.memory_store import (
    register_deployed_schema,
    unregister_deployed_schema,
)
from tests.utils.tiny_gliclass import tiny_gliclass
from tests.utils.vespa_test_helpers import make_config_manager

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

ADAPTER_FILES = [
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "router_labels.json",
]
RUN_NAME = re.compile(r"classifier_gateway_router_\d{8}_\d{6}_\d{6}")
# The settings the router finetuning tests train the tiny base with: 20
# reviewed decisions split 12 train / 3 validation / 5 holdout.
TINY = RouterAdapterRunOptions(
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
)


@pytest.fixture(scope="module")
def minio():
    manager = MinIOTestManager()
    instance = manager.start(name_prefix="router-adapter-cli")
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


@pytest.fixture
def cli_telemetry(phoenix_container):
    """A telemetry manager whose default project reads and writes the test
    Phoenix, as the CLI's does in the cluster. The manager is a process
    singleton, so the one an earlier test built is reset first."""
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    manager = TelemetryManager(
        TelemetryConfig(
            otlp_endpoint=phoenix_container["otlp_endpoint"],
            provider_config={
                "http_endpoint": phoenix_container["http_endpoint"],
                "grpc_endpoint": phoenix_container["grpc_endpoint"],
            },
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    yield manager
    manager.shutdown()
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


SHIPPED_PROFILES = json.loads(Path("configs/config.json").read_text())["backend"][
    "profiles"
]
# The services the shipped video and audio profiles embed with; a tenant's
# profile counts among its sources only when its services resolve.
SOURCE_SERVICES = {
    service: "http://inference.invalid"
    for service in ("vllm_omni_embed", "colbert_pylate", "clap_embed")
}


@pytest.fixture
def config_manager(shared_vespa, phoenix_container, approval_redis_url):
    manager = make_config_manager(shared_vespa, inference_service_urls=SOURCE_SERVICES)
    system = manager.get_system_config()
    system.redis_url = approval_redis_url
    system.telemetry_collector_endpoint = phoenix_container["grpc_endpoint"]
    system.telemetry_url = phoenix_container["http_endpoint"]
    manager.set_system_config(system)
    yield manager
    while _REGISTERED:
        unregister_deployed_schema(manager, *_REGISTERED.pop())


# (tenant_id, schema) rows _tenant registered, unregistered at teardown so a
# later deploy on the shared Vespa never meets their placeholder definitions.
_REGISTERED: list[tuple[str, str]] = []


def _keys(client, bucket: str) -> list[str]:
    return sorted(
        obj["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket)
        for obj in page.get("Contents", []) or []
    )


async def _tenant(cli_telemetry, phoenix_container, config_manager):
    """A tenant, in the canonical form the CLI's main hands its worker and the
    runtime writes spans under, serving video and audio, with reviewed
    decisions in its default project."""
    tenant_id, project, provider = await seed_reviewed_decisions(
        cli_telemetry,
        phoenix_container,
        project_name=None,
        tenant_id=canonical_tenant_id(f"acme_router_{uuid.uuid4().hex[:8]}"),
    )
    audio = SHIPPED_PROFILES["audio_clap_semantic"]
    config_manager.add_backend_profile(
        BackendProfileConfig.from_dict("audio_clap_semantic", audio),
        tenant_id=tenant_id,
    )
    for schema in ("video_embeddinggemma2_sv_chunk_30s", audio["schema_name"]):
        register_deployed_schema(config_manager, tenant_id, schema)
        _REGISTERED.append((tenant_id, schema))
    assert project == f"cogniverse-{tenant_id}"
    assert len(await settled_examples(provider, project)) == len(QUERIES)
    assert served_sources(config_manager, tenant_id) == ("video", "audio")
    return tenant_id


async def _run(
    tenant_id,
    base,
    tmp_path,
    bucket,
    config_manager,
    cli_telemetry,
    registry,
    options=TINY,
):
    return await run_router_adapter_training(
        tenant_id,
        base_model=base,
        adapter_storage_uri=f"s3://{bucket}",
        adapter_cache_dir=str(tmp_path / "cache"),
        schemas_dir=Path("configs/schemas"),
        options=options,
        config_manager=config_manager,
        telemetry_manager=cli_telemetry,
        registry=registry,
    )


async def test_a_run_writes_its_outcome_and_registers_the_adapter(
    cli_telemetry,
    phoenix_container,
    config_manager,
    registry,
    system_adapter,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    adapter_bucket,
):
    tenant_id = await _tenant(cli_telemetry, phoenix_container, config_manager)
    base = str(tiny_gliclass(tmp_path / "base"))

    outcome = await _run(
        tenant_id,
        base,
        tmp_path,
        adapter_bucket,
        config_manager,
        cli_telemetry,
        registry,
    )

    row = registry.get_adapter(outcome["adapter_id"])
    run_name = row.adapter_uri.removeprefix(f"s3://{adapter_bucket}/{tenant_id}/")
    assert RUN_NAME.fullmatch(run_name), row.adapter_uri
    assert outcome == {
        "status": "promote",
        "tenant_id": tenant_id,
        "adapter_id": row.adapter_id,
        "adapter_uri": row.adapter_uri,
        "shared_adapter_id": None,
        "promotion": {
            "decision": "promote",
            "candidate_accuracy": 1.0,
            "base_accuracy": 0.0,
            "active_accuracy": None,
            "wins": 5,
            "losses": 0,
            "p_value": 0.03125,
            "gate_passed": None,
        },
        "router_gate": None,
        "counts": {"real": 0, "annotated": len(QUERIES), "generated": 0, "open": 0},
        "router_thresholds": row.metrics["router_thresholds"],
    }
    assert (row.tenant_id, row.agent_type, row.status, row.model_type) == (
        tenant_id,
        "gateway_router",
        "active",
        "classifier",
    )
    assert _keys(minio.boto3_client(), adapter_bucket) == [
        f"{tenant_id}/{run_name}/{name}" for name in ADAPTER_FILES
    ]


async def test_a_tenant_run_starts_from_the_active_system_adapter(
    cli_telemetry,
    phoenix_container,
    config_manager,
    registry,
    system_adapter,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    adapter_bucket,
):
    tenant_id = await _tenant(cli_telemetry, phoenix_container, config_manager)
    base = str(tiny_gliclass(tmp_path / "base"))
    shared_id = await register_router_adapter(
        registry, SYSTEM_TENANT_ID, base, tmp_path / "shared", "audio"
    )
    system_adapter.append(shared_id)
    registry.activate_adapter(shared_id)

    outcome = await _run(
        tenant_id,
        base,
        tmp_path,
        adapter_bucket,
        config_manager,
        cli_telemetry,
        registry,
        TINY.model_copy(update={"learning_rate": 1e-9, "head_learning_rate": 1e-9}),
    )

    # Training barely moves the weights it started from, so the candidate
    # scores the shared adapter's 1.0, which is also the base it must beat.
    assert (
        outcome["status"],
        outcome["shared_adapter_id"],
        outcome["promotion"]["candidate_accuracy"],
        outcome["promotion"]["base_accuracy"],
        outcome["promotion"]["active_accuracy"],
    ) == ("keep", shared_id, 1.0, 1.0, None)
    assert (
        registry.get_adapter(outcome["adapter_id"]).metrics["shared_adapter_id"]
        == shared_id
    )
    assert registry.get_active_adapter(tenant_id, "gateway_router") is None


async def test_a_run_with_storage_down_raises_naming_it_and_registers_nothing(
    cli_telemetry,
    phoenix_container,
    config_manager,
    registry,
    system_adapter,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    adapter_bucket,
):
    tenant_id = await _tenant(cli_telemetry, phoenix_container, config_manager)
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

    with pytest.raises(RuntimeError) as raised:
        await _run(
            tenant_id,
            base,
            tmp_path,
            adapter_bucket,
            config_manager,
            cli_telemetry,
            registry,
        )

    assert re.fullmatch(
        rf"Adapter publication for tenant={tenant_id} run=run_\S+ failed",
        str(raised.value),
    ), str(raised.value)
    upload = str(raised.value.__cause__.__cause__)
    assert re.fullmatch(
        rf"Failed to upload adapter for tenant {tenant_id} to "
        rf"s3://{adapter_bucket}/{tenant_id}/classifier_gateway_router_\S+",
        upload,
    ), upload
    assert registry.list_adapters(tenant_id, agent_type="gateway_router") == []


@pytest.mark.parametrize("question", ["steps", "wants"])
async def test_a_tenant_is_refused_a_steps_or_wants_run_before_any_work(
    cli_telemetry, config_manager, registry, tmp_path, question
):
    before = {adapter.adapter_id for adapter in registry.list_adapters("acme:acme")}

    with pytest.raises(ValueError) as raised:
        await _run(
            "acme:acme",
            str(tmp_path / "base"),
            tmp_path,
            "no-bucket",
            config_manager,
            cli_telemetry,
            registry,
            options=RouterAdapterRunOptions(question=question),
        )

    assert str(raised.value) == (
        f"the {question} adapter is trained for __system__, which every tenant "
        "is served by, not for acme:acme"
    )
    assert not (tmp_path / "cache").exists()
    assert {a.adapter_id for a in registry.list_adapters("acme:acme")} == before
