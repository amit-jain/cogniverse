"""
Integration test configuration for finetuning tests.

Provides fixtures for testing adapter registry with real Vespa, and a Redis
for the approval storage.
"""

import logging
import os
import socket
import subprocess
import time

import pytest

# Import vespa backend to trigger self-registration
import cogniverse_vespa  # noqa: F401

logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def approval_redis_url():
    """A Redis container for one test module's approval storage."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    container_name = f"cogniverse-finetuning-approval-redis-{os.getpid()}-{port}"
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{port}:6379",
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start Redis: {result.stderr}")

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ping = subprocess.run(
            ["docker", "exec", container_name, "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if ping.stdout.strip() == "PONG":
            break
        time.sleep(0.25)
    else:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
        pytest.fail("Redis did not become ready within 30 seconds")

    try:
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)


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


@pytest.fixture(scope="module")
def minio():
    from tests.system.minio_test_manager import MinIOTestManager

    with MinIOTestManager().lifecycle(name_prefix="open-corpus-mirror") as instance:
        yield instance


@pytest.fixture
def corpus_mirror(minio):
    """A bucket of this test's own as the open corpus mirror root, with the
    adapter storage connection pointed at the MinIO container."""
    import uuid

    from cogniverse_core.adapters.storage import (
        S3StorageConfig,
        configure_adapter_storage_defaults,
        configured_adapter_storage_defaults,
    )

    bucket = f"corpus-{uuid.uuid4().hex[:12]}"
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
        yield bucket, f"s3://{bucket}/open-router-corpus"
    finally:
        configure_adapter_storage_defaults(previous)


@pytest.fixture
def system_adapter(registry):
    """The active ``__system__`` router adapter for one test: the one the
    test activates, or none. Adapters the test appends are deleted and
    whatever was active before is restored."""
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_router")
    if previous is not None:
        registry.deactivate_adapter(previous.adapter_id)
    owned = []
    try:
        yield owned
    finally:
        for adapter_id in owned:
            registry.delete_adapter(adapter_id)
        if previous is not None:
            registry.activate_adapter(previous.adapter_id)
