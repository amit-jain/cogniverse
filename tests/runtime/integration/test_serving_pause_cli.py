"""The optimization CLI's serving-pause modes against a real config store: the
check a workflow's ``when`` reads, and its failure when the store is down."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest

from cogniverse_core.query.serving_pause import current_serving_pause
from cogniverse_vespa.config.config_store import VespaConfigStore
from cogniverse_vespa.metadata_schemas import create_config_metadata_schema
from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
from tests.conftest import _shared_vespa_application_package
from tests.utils.vespa_docker import VespaDockerManager

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pause_store_port():
    """A Vespa of this module's own: the pause record is one global row, so a
    shared store would hand it to every other test reading it."""
    manager = VespaDockerManager()
    info = manager.start_container(f"serving-pause-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(
            lambda: _shared_vespa_application_package([create_config_metadata_schema()])
        )
        manager.wait_for_application_ready(info)
        yield info["http_port"]
    finally:
        manager.stop_container(info)


def _cli(backend_port: int, mode: str, *args: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "BACKEND_URL": "http://127.0.0.1",
        "BACKEND_PORT": str(backend_port),
    }
    return subprocess.run(
        [sys.executable, "-m", "cogniverse_runtime.optimization_cli", "--mode", mode]
        + list(args),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_check_reads_paused_while_a_run_holds_serving_and_clear_after(
    pause_store_port,
):
    store = VespaConfigStore(
        backend_url="http://localhost", backend_port=pause_store_port
    )
    before = _cli(pause_store_port, "serving-pause-check")
    paused = _cli(
        pause_store_port,
        "pause-serving",
        "--run",
        "manual-optimize-router-adapter-abcde",
        "--services",
        "vllm_colpali,vllm_asr",
    )
    during = _cli(pause_store_port, "serving-pause-check")
    recorded = current_serving_pause(store)
    resumed = _cli(pause_store_port, "resume-serving")
    after = _cli(pause_store_port, "serving-pause-check")

    assert [(step.returncode, step.stdout) for step in (before, during, after)] == [
        (0, "clear\n"),
        (0, "paused\n"),
        (0, "clear\n"),
    ], (
        before.stderr,
        during.stderr,
        after.stderr,
    )
    assert (paused.returncode, resumed.returncode) == (0, 0), (
        paused.stderr,
        resumed.stderr,
    )
    assert (recorded.run, recorded.services) == (
        "manual-optimize-router-adapter-abcde",
        ("vllm_asr", "vllm_colpali"),
    )
    assert current_serving_pause(store) is None


def test_a_store_that_cannot_answer_fails_the_check_without_a_token():
    check = _cli(9, "serving-pause-check")

    assert (check.returncode, check.stdout) == (1, ""), check.stderr
