"""``scripts/deploy_json_schema.py`` against a Vespa of its own.

The script deploys an application holding one schema, so it needs an instance
serving nothing else.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import requests

from tests.utils.vespa_docker import VespaDockerManager

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "deploy_json_schema.py"
SCHEMAS = REPO_ROOT / "configs" / "schemas"


@pytest.fixture(scope="module")
def empty_vespa():
    manager = VespaDockerManager()
    container = manager.start_container("test_deploy_json_schema_script")
    try:
        manager.wait_for_config_ready(container)
        yield container
    finally:
        manager.stop_container(container)


def _deploy(vespa: dict, schema: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(SCHEMAS / f"{schema}_schema.json"),
            "--config-port",
            str(vespa["config_port"]),
            "--data-port",
            str(vespa["http_port"]),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _count(vespa: dict, schema: str) -> int:
    answer = requests.get(
        f"{vespa['base_url']}/search/",
        params={"yql": f"select * from {schema} where true"},
        timeout=10,
    )
    assert answer.status_code == 200, answer.text
    assert "errors" not in answer.json()["root"], answer.text
    return answer.json()["root"]["fields"]["totalCount"]


def test_the_script_serves_its_schema_and_a_second_one_is_refused(
    empty_vespa, monkeypatch
):
    first = _deploy(empty_vespa, "agent_memories")

    assert first.returncode == 0, first.stdout + first.stderr
    assert "Vespa answers queries of 'agent_memories'" in first.stdout
    assert _count(empty_vespa, "agent_memories") == 0

    second = _deploy(empty_vespa, "config_metadata")

    assert second.returncode == 1, second.stdout + second.stderr
    assert "❌ Deployment failed: 400" in second.stdout
    assert _count(empty_vespa, "agent_memories") == 0

    # A schema Vespa does not serve is not verified by Vespa answering.
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from deploy_json_schema import verify_deployment

    port = empty_vespa["http_port"]
    assert verify_deployment("agent_memories", "localhost", port, timeout=5) is True
    assert verify_deployment("config_metadata", "localhost", port, timeout=1) is False
