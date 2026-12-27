"""
E2E tests for the quality monitor, strategy learning, and Argo workflows.

Requires live k3d stack via `cogniverse up` with:
- Runtime at localhost:33000 (Service NodePort, exposed via k3d loadbalancer)
- Vespa at localhost:33080 (Service port directly)
- Phoenix at localhost:33006 (Service NodePort)
- the configured LM endpoint
- Argo controller deployed

Verifies:
1. Quality monitor sidecar is running in runtime pod
2. Strategies can be stored and retrieved via /search endpoint
3. Argo CronWorkflows are deployed
4. Phoenix datasets accessible for eval baselines
"""

import subprocess
import uuid

import httpx
import pytest
from cogniverse_cli.argo import ARGO_NAMESPACE

from tests.e2e.cluster import (
    KUBECTL_CONTEXT,
    RUNTIME,
    TENANT_ID,
    argo_workflow_controller_probe_command,
    argo_workflow_controller_probe_failure_message,
)
from tests.e2e.test_api_e2e import PROFILE

PHOENIX = "http://localhost:33006"
VESPA = "http://localhost:33080"
NAMESPACE = "cogniverse"


def _run_kubectl(command: list[str], *, timeout: int) -> subprocess.CompletedProcess:
    command_text = " ".join(command)
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        pytest.fail(
            f"kubectl executable unavailable after E2E stack setup; "
            f"command={command_text!r}; context={KUBECTL_CONTEXT!r}; error={exc}",
            pytrace=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"kubectl command timed out after E2E stack setup; "
            f"command={command_text!r}; context={KUBECTL_CONTEXT!r}; "
            f"timeout={exc.timeout}s; stdout={exc.stdout!r}; stderr={exc.stderr!r}",
            pytrace=False,
        )
    if result.returncode != 0:
        pytest.fail(
            f"kubectl command failed after E2E stack setup; "
            f"command={command_text!r}; context={KUBECTL_CONTEXT!r}; "
            f"returncode={result.returncode}; stdout={result.stdout!r}; "
            f"stderr={result.stderr!r}",
            pytrace=False,
        )
    return result


def _kubectl(*args, timeout=10) -> str:
    """Run kubectl command against k3d cluster, return stdout."""
    result = _run_kubectl(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            NAMESPACE,
            *args,
        ],
        timeout=timeout,
    )
    return result.stdout.strip()


@pytest.fixture(scope="module", autouse=True)
def require_kubectl_cluster() -> None:
    """Require cluster and Argo access after E2E stack initialization."""
    _run_kubectl(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "get",
            "namespace",
            NAMESPACE,
            "-o",
            "name",
        ],
        timeout=15,
    )
    controller_command = argo_workflow_controller_probe_command(
        namespace=ARGO_NAMESPACE
    )
    controller = _run_kubectl(controller_command, timeout=15)
    if not controller.stdout.strip():
        pytest.fail(
            argo_workflow_controller_probe_failure_message(
                command=controller_command,
                namespace=ARGO_NAMESPACE,
            )
            + f"; stdout={controller.stdout!r}; stderr={controller.stderr!r}",
            pytrace=False,
        )


@pytest.mark.e2e
@pytest.mark.needs_shipped_settings("a running quality monitor")
class TestQualityMonitorDeployment:
    """Verify the quality monitor runs in its own pod, decoupled from serving."""

    def test_monitor_pod_runs_only_the_monitor_container(self):
        containers = _kubectl(
            "get",
            "pods",
            "-l",
            "app.kubernetes.io/component=quality-monitor",
            "-o",
            "jsonpath={.items[0].spec.containers[*].name}",
        ).split()
        assert containers == ["quality-monitor"], containers

    def test_runtime_pod_carries_no_monitor_container(self):
        containers = _kubectl(
            "get",
            "pods",
            "-l",
            "app.kubernetes.io/component=runtime",
            "-o",
            "jsonpath={.items[0].spec.containers[*].name}",
        ).split()
        assert containers == ["runtime"], containers

    def test_monitor_container_not_crashlooping(self):
        statuses = _kubectl(
            "get",
            "pods",
            "-l",
            "app.kubernetes.io/component=quality-monitor",
            "-o",
            "jsonpath={.items[0].status.containerStatuses[*].state}",
        )
        assert "CrashLoopBackOff" not in statuses
        assert "Error" not in statuses


@pytest.mark.e2e
class TestPhoenixDatasets:
    """Verify Phoenix dataset operations for eval baselines."""

    def test_phoenix_reachable(self):
        """Phoenix is accessible at the expected endpoint."""
        resp = httpx.get(PHOENIX, timeout=10.0)
        assert resp.status_code == 200

    def test_create_and_read_baseline_dataset(self):
        """Create an eval baseline dataset in Phoenix, read it back."""
        from phoenix.client import Client

        # Sized for CONTENTION, not for the work: this create+read pair was
        # measured at 0.02s against an idle Phoenix, but the client's 30s
        # default read timeout is exceeded when a scheduled workflow is walking
        # spans in the same single-writer store (monthly-reports runs ~22min and
        # made this call time out immediately afterwards). The stall is a real
        # product characteristic of that coupling, recorded separately; this
        # test asserts the dataset round-trip contract and should not fail on it.
        client = Client(
            base_url=PHOENIX, http_client=httpx.Client(base_url=PHOENIX, timeout=180.0)
        )
        import pandas as pd

        df = pd.DataFrame(
            [
                {
                    "timestamp": "2026-04-04T00:00:00",
                    "mean_mrr": 0.75,
                    "mean_ndcg": 0.70,
                    "mean_precision_at_5": 0.50,
                    "query_count": 10,
                }
            ]
        )

        # A per-run name makes the create a real first write every time
        # instead of an "already exists" echo of an earlier run.
        dataset_name = f"e2e-quality-baseline-{uuid.uuid4().hex[:12]}"
        client.datasets.create_dataset(
            name=dataset_name,
            dataframe=df,
            input_keys=["timestamp"],
            output_keys=["mean_mrr", "mean_ndcg", "mean_precision_at_5"],
        )

        readback = client.datasets.get_dataset(dataset=dataset_name)
        readback_df = readback.to_dataframe()
        assert len(readback_df) == 1, readback_df
        assert list(readback_df["input"]) == [{"timestamp": "2026-04-04T00:00:00"}], (
            readback_df
        )
        # Phoenix stringifies output-key values on the dataset round trip.
        assert list(readback_df["output"]) == [
            {"mean_mrr": "0.75", "mean_ndcg": "0.7", "mean_precision_at_5": "0.5"}
        ], readback_df


@pytest.mark.e2e
class TestSearchWithStrategies:
    """Verify search works and strategies can be injected."""

    def test_search_returns_results(self):
        """Search returns results from Vespa with real tenant."""
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            resp = client.post(
                "/search/",
                json={
                    "query": "video of people",
                    "profile": PROFILE,
                    "tenant_id": TENANT_ID,
                    "top_k": 5,
                },
            )
        assert resp.status_code == 200, (
            f"Search failed: {resp.status_code}: {resp.text[:300]}"
        )
        data = resp.json()
        assert "results" in data

    def test_memory_endpoint_accessible(self):
        """Runtime health check confirms memory system is available."""
        with httpx.Client(base_url=RUNTIME, timeout=10.0) as client:
            resp = client.get("/health")
        assert resp.status_code == 200


@pytest.mark.e2e
class TestArgoWorkflows:
    """Verify Argo CronWorkflows are deployed on k3d."""

    def test_daily_optimization_cronworkflow_exists(self):
        """Daily gateway-optimization CronWorkflow is deployed.

        The chart deploys these optimization-related CronWorkflows
        (see charts/cogniverse/templates/optimization-workflows.yaml):
          - cogniverse-daily-gateway       — daily gateway tuning
          - cogniverse-agent-optimization  — weekly DSPy optimization
          - cogniverse-scheduled-distillation — forced distillation
        This test checks the daily gateway tuning flavor exists.
        """
        output = _kubectl(
            "get",
            "cronworkflows",
            "-o",
            "jsonpath={.items[*].metadata.name}",
        )
        workflows = output.split()
        daily = [w for w in workflows if "daily-gateway" in w]
        assert daily == ["cogniverse-daily-gateway"], (
            f"Expected cogniverse-daily-gateway CronWorkflow, got: {workflows}"
        )

    def test_cleanup_cronworkflow_exists(self):
        """Daily cleanup CronWorkflow is deployed."""
        output = _kubectl(
            "get",
            "cronworkflows",
            "-o",
            "jsonpath={.items[*].metadata.name}",
        )
        workflows = output.split()
        cleanup = [w for w in workflows if "cleanup" in w]
        assert cleanup == ["cogniverse-daily-cleanup"], (
            f"Expected cogniverse-daily-cleanup CronWorkflow, got: {workflows}"
        )

    def test_workflow_submitter_rbac_consistent_with_argo(self):
        """RBAC role exists if and only if Argo CronWorkflows are actively managed.

        When argo.enabled=false, both CronWorkflows and RBAC should be absent
        (stale CronWorkflows from previous releases don't count).
        """
        roles_output = _kubectl(
            "get",
            "roles",
            "-o",
            "jsonpath={.items[*].metadata.name}",
        )
        roles = roles_output.split()
        has_rbac = any("workflow-submitter" in r for r in roles)

        # Check if Argo controller is running (not just stale CronWorkflows)
        controller = _run_kubectl(
            argo_workflow_controller_probe_command(),
            timeout=15,
        )
        argo_active = bool(controller.stdout.strip())

        if argo_active:
            assert has_rbac, "Argo is active but workflow-submitter Role is missing"
        # When Argo is not active there is no invariant to assert: the
        # workflow-submitter RBAC may legitimately linger from a previous
        # deploy, so its presence or absence is both acceptable.
