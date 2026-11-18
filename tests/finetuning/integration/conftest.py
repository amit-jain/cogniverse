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
