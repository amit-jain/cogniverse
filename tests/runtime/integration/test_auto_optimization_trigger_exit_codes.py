"""Exit codes of ``scripts/auto_optimization_trigger.py`` run as the Argo
CronWorkflow runs it: a subprocess against the test Vespa config store.

0 = triggered, 1 = skipped, 2 = error. A read that fails is an error, never
a skip.
"""

import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from cogniverse_foundation.config.unified_config import RoutingConfigUnified

pytestmark = [pytest.mark.integration]

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = _REPO / "scripts" / "auto_optimization_trigger.py"


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_trigger(tenant_id: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--tenant-id",
            tenant_id,
            "--module",
            "routing",
        ],
        cwd=_REPO,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )


def _error_lines(stderr: str) -> list:
    return [
        line
        for line in stderr.splitlines()
        if line.startswith("auto-optimization trigger failed: ")
    ]


class TestAutoOptimizationTriggerExitCodes:
    def test_trace_count_read_failure_exits_2_with_the_error(
        self, vespa_instance, config_manager
    ):
        tenant_id = f"aot_{uuid.uuid4().hex[:8]}"
        phoenix_port = _dead_port()

        result = _run_trigger(
            tenant_id,
            {
                "BACKEND_URL": "http://localhost",
                "BACKEND_PORT": str(vespa_instance["http_port"]),
                "TELEMETRY_HTTP_ENDPOINT": f"http://127.0.0.1:{phoenix_port}",
                "TELEMETRY_OTLP_ENDPOINT": f"127.0.0.1:{_dead_port()}",
            },
        )

        assert result.returncode == 2, result.stderr
        assert _error_lines(result.stderr) == [
            "auto-optimization trigger failed: RuntimeError: Trace count read "
            f"from http://127.0.0.1:{phoenix_port} (project cogniverse-{tenant_id}) "
            "failed: ConnectError: All connection attempts failed"
        ]
        assert "Insufficient traces" not in result.stderr

    def test_disabled_routing_config_exits_1(self, vespa_instance, config_manager):
        tenant_id = f"aot_{uuid.uuid4().hex[:8]}"
        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=tenant_id, enable_auto_optimization=False),
            tenant_id=tenant_id,
        )

        result = _run_trigger(
            tenant_id,
            {
                "BACKEND_URL": "http://localhost",
                "BACKEND_PORT": str(vespa_instance["http_port"]),
                "TELEMETRY_HTTP_ENDPOINT": f"http://127.0.0.1:{_dead_port()}",
                "TELEMETRY_OTLP_ENDPOINT": f"127.0.0.1:{_dead_port()}",
            },
        )

        assert result.returncode == 1, result.stderr
        assert _error_lines(result.stderr) == []
        assert "Auto-optimization is disabled in config" in result.stderr

    def test_config_store_read_failure_exits_2_with_the_error(self):
        backend_port = _dead_port()

        result = _run_trigger(
            f"aot_{uuid.uuid4().hex[:8]}",
            {
                "BACKEND_URL": "http://127.0.0.1",
                "BACKEND_PORT": str(backend_port),
                "TELEMETRY_HTTP_ENDPOINT": f"http://127.0.0.1:{_dead_port()}",
                "TELEMETRY_OTLP_ENDPOINT": f"127.0.0.1:{_dead_port()}",
            },
        )

        assert result.returncode == 2, result.stderr
        errors = _error_lines(result.stderr)
        assert len(errors) == 1, result.stderr
        assert errors[0].startswith(
            "auto-optimization trigger failed: ConfigStoreUnavailableError: "
        )
        assert f"port={backend_port}" in errors[0]
