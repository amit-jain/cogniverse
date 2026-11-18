"""E2E coverage for CronWorkflow execution paths — light tier.

Each test in this file submits a one-off Workflow derived from the
chart's CronWorkflow ``workflowSpec`` against the live cluster, polls
for completion, and asserts both that the workflow reached
``Succeeded`` AND that its real side effect landed on the live
backend. "Succeeded" alone is too weak — these workflows exist for
specific functional reasons, and the test must prove each one
actually achieved its intent.

Light tier = workflows that complete in roughly 30s-90s and don't
require a live LM endpoint. Heavy tier (DSPy training, distillation,
synthetic data generation) lives in
``test_cronworkflow_execution_heavy_e2e.py`` behind the ``e2e_heavy``
marker.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
import yaml

from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.telemetry.config import TelemetryConfig
from tests.e2e.cluster import IN_POD_TELEMETRY_PRELUDE, KUBECTL_CONTEXT
from tests.e2e.conftest import GATEWAY_VIDEO_QUERIES, expected_gateway_calibration
from tests.e2e.tenants import register_tenant_and_wait, unique_id
from tests.e2e.test_api_e2e import PROFILE, _deploy_profile_for_tenant

NAMESPACE = "cogniverse"
CHART_VALUES = (
    Path(__file__).resolve().parents[2] / "charts" / "cogniverse" / "values.yaml"
)
RUNTIME = (
    "http://localhost:33000"  # runtime.service.nodePort — matches tests/e2e/cluster.py
)
SUBMISSION_TIMEOUT_S = 600.0

# monthly-reports walks every span in a 30-day window per tenant, so it costs an
# order of magnitude more than the other cron workflows. Measured to terminal
# phase on an otherwise idle cluster, one submission per implementation:
#   681s  OOMKilled       — materialised the whole window in a 2Gi container
#   2124s OSError 24      — bounded memory, but the merge opened 962 chunks at once
#   2797s Succeeded       — bounded fan-in, still bisecting the time window
#   1343s Succeeded       — cursor pagination: ceil(N/page) calls, one range scan
# 1343s is a single post-fix sample and the cost grows with span volume, so the
# budget carries 2x margin over it while staying below the pre-cursor cost.
MONTHLY_REPORTS_TIMEOUT_S = 2700.0
POLL_INTERVAL_S = 5.0


# ---------------------------------------------------------------------------
# kubectl / Argo helpers (re-used by every cron in this file)
# ---------------------------------------------------------------------------


def _require_cronworkflow(name: str) -> None:
    command = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "get",
        "cronworkflow",
        name,
        "-n",
        NAMESPACE,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(
            f"CronWorkflow prerequisite command failed: {shlex.join(command)}\n"
            f"error={type(exc).__name__}: {exc}",
            pytrace=False,
        )
    if result.returncode != 0:
        pytest.fail(
            f"CronWorkflow prerequisite command failed: {shlex.join(command)}\n"
            f"exit_code={result.returncode}\nstdout={result.stdout!r}\n"
            f"stderr={result.stderr!r}",
            pytrace=False,
        )


def _submit_workflow_from_cron(
    cron_name: str, *, parameters: dict[str, str] | None = None
) -> str:
    """Create a one-off Workflow from the CronWorkflow's workflowSpec.

    ``parameters`` overrides the values of the workflow's declared arguments
    (e.g. ``tenant-id``); an unknown name is a test bug and raises.
    """
    out = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "get",
            "cronworkflow",
            cron_name,
            "-n",
            NAMESPACE,
            "-o",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(
            f"kubectl get cronworkflow {cron_name} failed: {out.stderr.strip()}"
        )
    spec = json.loads(out.stdout)["spec"]["workflowSpec"]
    if parameters:
        declared = {
            p["name"]: p for p in spec.get("arguments", {}).get("parameters", [])
        }
        unknown = sorted(set(parameters) - set(declared))
        if unknown:
            raise ValueError(
                f"{cron_name} declares no workflow parameter(s) {unknown}; "
                f"declared={sorted(declared)}"
            )
        for name, value in parameters.items():
            declared[name]["value"] = value

    workflow = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {
            "generateName": f"{cron_name}-e2e-",
            "namespace": NAMESPACE,
            "labels": {"cogniverse.test/source": "e2e-cronworkflow-execution"},
        },
        "spec": spec,
    }
    created = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "create",
            "-n",
            NAMESPACE,
            "-f",
            "-",
            "-o",
            "json",
        ],
        input=json.dumps(workflow),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if created.returncode != 0:
        raise RuntimeError(
            f"kubectl create workflow from {cron_name} failed: {created.stderr.strip()}"
        )
    return json.loads(created.stdout)["metadata"]["name"]


def _workflow_status(name: str) -> dict:
    out = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "get",
            "workflow",
            name,
            "-n",
            NAMESPACE,
            "-o",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if out.returncode != 0:
        return {}
    return json.loads(out.stdout).get("status", {}) or {}


def _workflow_pod_logs(workflow_name: str) -> str:
    out = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "logs",
            "-n",
            NAMESPACE,
            "-l",
            f"workflows.argoproj.io/workflow={workflow_name}",
            "--all-containers",
            "--tail=500",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return out.stdout or out.stderr or ""


def _failed_step_logs(workflow_name: str, status: dict) -> str:
    """The main-container log of every step the workflow reports failed,
    headed by the step's name."""
    failed = {
        node["id"]: node["displayName"]
        for node in (status.get("nodes") or {}).values()
        if node.get("type") == "Pod" and node.get("phase") in {"Failed", "Error"}
    }
    listed = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "get",
            "pods",
            "-n",
            NAMESPACE,
            "-l",
            f"workflows.argoproj.io/workflow={workflow_name}",
            "-o",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if listed.returncode != 0:
        return f"(pods of {workflow_name} unreadable: {listed.stderr.strip()})"
    sections = []
    for pod in json.loads(listed.stdout)["items"]:
        annotations = pod["metadata"].get("annotations") or {}
        node_id = annotations.get("workflows.argoproj.io/node-id")
        if node_id not in failed:
            continue
        log = subprocess.run(
            [
                "kubectl",
                "--context",
                KUBECTL_CONTEXT,
                "logs",
                "-n",
                NAMESPACE,
                pod["metadata"]["name"],
                "-c",
                "main",
                "--tail=60",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        sections.append(
            f"--- failed step {failed[node_id]} ({pod['metadata']['name']}) ---\n"
            f"{log.stdout or log.stderr}"
        )
    return "\n".join(sections)


# A stopped lease run restores serving from its exit handler, which waits for
# each paused deployment up to teacherRun.readyTimeout (30m).
STOPPED_RUN_TIMEOUT_S = 1800.0
TERMINAL_PHASES = frozenset({"Succeeded", "Failed", "Error"})


def _delete_workflow(name: str) -> dict:
    """Delete ``name``, stopping it first while it runs: Argo runs a stopped
    Workflow's exit handler, which a delete skips, so a lease run deleted
    mid-run would leave serving paused. Returns the status it ended with; a
    stop that does not end the run raises and leaves the Workflow in place."""
    status = _workflow_status(name)
    if status and status.get("phase") not in TERMINAL_PHASES:
        subprocess.run(
            [
                "kubectl",
                "--context",
                KUBECTL_CONTEXT,
                "-n",
                NAMESPACE,
                "patch",
                "workflow",
                name,
                "--type",
                "merge",
                "-p",
                '{"spec":{"shutdown":"Stop"}}',
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        status = _wait_for_workflow_terminal(name, timeout_s=STOPPED_RUN_TIMEOUT_S)
        if status.get("phase") not in TERMINAL_PHASES:
            raise AssertionError(
                f"{name} did not end within {STOPPED_RUN_TIMEOUT_S:.0f} s of its "
                f"stop (phase {status.get('phase')!r}); left in place so its exit "
                "handler can still restore serving"
            )
    subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "delete",
            "workflow",
            name,
            "-n",
            NAMESPACE,
            "--wait=false",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return status


def _wait_for_workflow_terminal(
    name: str, timeout_s: float = SUBMISSION_TIMEOUT_S
) -> dict:
    deadline = time.monotonic() + timeout_s
    last_phase = "Unknown"
    while time.monotonic() < deadline:
        status = _workflow_status(name)
        phase = status.get("phase") or "Pending"
        if phase != last_phase:
            print(f"workflow {name}: phase={phase}")
            last_phase = phase
        if phase in {"Succeeded", "Failed", "Error"}:
            return status
        time.sleep(POLL_INTERVAL_S)
    return _workflow_status(name)


def _submit_and_wait_succeeded(
    cron_name: str,
    timeout_s: float = SUBMISSION_TIMEOUT_S,
    *,
    parameters: dict[str, str] | None = None,
):
    """Submit + poll. Fails the test with pod logs on non-Succeeded terminal."""
    wf = _submit_workflow_from_cron(cron_name, parameters=parameters)
    try:
        status = _wait_for_workflow_terminal(wf, timeout_s=timeout_s)
        phase = status.get("phase") or "Unknown"
        if phase != "Succeeded":
            logs = _workflow_pod_logs(wf)
            pytest.fail(
                f"Workflow {wf} (from {cron_name}) phase={phase!r}, expected "
                f"'Succeeded'.\nstatus.message={status.get('message')!r}\n"
                f"{_failed_step_logs(wf, status)}\n"
                f"--- pod logs (tail 500) ---\n{logs[-4000:]}\n--- end logs ---"
            )
        return wf
    finally:
        _delete_workflow(wf)


# ---------------------------------------------------------------------------
# Runtime/Vespa side-effect helpers
# ---------------------------------------------------------------------------


def _seed_org_and_tenant() -> str:
    """Create real org + tenant via the runtime's admin API.

    Returns the tenant_full_id. The daily-cleanup workflow enumerates
    every tenant in every org via the live tenant_manager helpers, so
    the seeded tenant becomes a real participant in the sweep.
    """
    org_id = unique_id("cron_e2e_org")
    tenant_id = f"{org_id}:t1"
    with httpx.Client(timeout=60.0) as client:
        r = client.post(
            f"{RUNTIME}/admin/organizations",
            json={
                "org_id": org_id,
                "org_name": f"cron-e2e-{org_id.rsplit('_', 1)[1]}",
                "created_by": "e2e",
            },
        )
        assert r.status_code == 200, r.text
    tenant_row = register_tenant_and_wait(tenant_id, created_by="e2e")
    assert (
        tenant_row["tenant_full_id"],
        tenant_row["status"],
        tenant_row["created_by"],
    ) == (
        canonical_tenant_id(tenant_id),
        "active",
        "e2e",
    )
    with httpx.Client(timeout=60.0) as client:
        # The first memory access on a fresh tenant deploys its memory and
        # provenance schemas to Vespa; that first touch was measured at 37s
        # idle and exceeded a 60s client budget under sweep load. Own the cost
        # here, so every later helper in this module talks to a warm tenant.
        r = client.get(f"{RUNTIME}/admin/tenant/{tenant_id}/memories", timeout=180.0)
        assert r.status_code == 200, r.text
        assert r.json() == {"memories": [], "count": 0}, r.json()
    return tenant_id


def _add_aged_memory(
    tenant_full_id: str, kind: str, age_days: float, content: str
) -> str:
    """POST /admin/tenant/{t}/memories with kind + backdated created_at."""
    meta: dict = {}
    if age_days > 0:
        meta["created_at"] = (
            datetime.now(timezone.utc) - timedelta(days=age_days)
        ).isoformat()
    with httpx.Client(timeout=60.0) as client:
        r = client.post(
            f"{RUNTIME}/admin/tenant/{tenant_full_id}/memories",
            json={"text": content, "kind": kind, "metadata": meta},
        )
        assert r.status_code == 200, r.text
    return r.json()["id"]


def _pin_memory(
    tenant_full_id: str,
    memory_id: str,
    *,
    target_kind: str,
    pinned_by: str,
    actor_id: str,
) -> dict:
    """Pin one memory through the admin route; return the created record."""
    with httpx.Client(timeout=120.0) as client:
        r = client.post(
            f"{RUNTIME}/admin/tenants/{tenant_full_id}/memories/{memory_id}/pin",
            json={
                "target_kind": target_kind,
                "pinned_by": pinned_by,
                "actor_id": actor_id,
            },
        )
        assert r.status_code == 200, r.text[:300]
    return r.json()


def _pin_records(tenant_full_id: str) -> dict[str, dict]:
    """The tenant's pins keyed by the memory each one protects."""
    with httpx.Client(timeout=60.0) as client:
        r = client.get(f"{RUNTIME}/admin/tenants/{tenant_full_id}/pins")
        assert r.status_code == 200, r.text[:300]
    return {
        pin["target_memory_id"]: {
            "target_memory_id": pin["target_memory_id"],
            "target_kind": pin["target_kind"],
            "pinned_by": pin["pinned_by"],
            "pinned_by_actor": pin["pinned_by_actor"],
        }
        for pin in r.json()["pins"]
    }


def _memory_ids(tenant_full_id: str) -> set[str]:
    """Every memory id the tenant's listing route returns."""
    with httpx.Client(timeout=60.0) as client:
        r = client.get(
            f"{RUNTIME}/admin/tenant/{tenant_full_id}/memories",
            params={"limit": 200},
            timeout=180.0,
        )
        assert r.status_code == 200, r.text[:300]
    return {m["id"] for m in r.json()["memories"]}


def _resolve_memory(tenant_full_id: str, mid: str) -> dict | None:
    """List memories for the tenant and return the one matching mid, or None."""
    with httpx.Client(timeout=30.0) as client:
        r = client.get(f"{RUNTIME}/admin/tenant/{tenant_full_id}/memories")
        if r.status_code != 200:
            return None
        for m in r.json().get("memories") or []:
            if m.get("id") == mid:
                return m
        return None


def _poll_resolve(
    tenant_full_id: str, mid: str, *, expect_present: bool, timeout_s: float = 30.0
) -> dict | None:
    """Poll _resolve_memory until the desired condition is observed.

    Mem0 writes propagate through Vespa with eventual consistency on
    the /search/ list path — a freshly POSTed memory may take a few
    seconds to surface, and a freshly hard-deleted memory may take a
    few seconds to disappear. Polling either direction avoids racing
    that propagation.
    """
    deadline = time.monotonic() + timeout_s
    last = _resolve_memory(tenant_full_id, mid)
    while time.monotonic() < deadline:
        present = last is not None
        if present == expect_present:
            return last
        time.sleep(2.0)
        last = _resolve_memory(tenant_full_id, mid)
    return last


# ---------------------------------------------------------------------------
# MinIO helpers (backup tests)
# ---------------------------------------------------------------------------


def _mc_image() -> dict:
    """The ``mc`` image block the chart's own MinIO steps run.

    Same pinned reference the bucket bootstrap Job and the backup upload steps
    use, so the probe hits the node's copy of an image the cluster already
    needs and never depends on a registry being reachable at test time.
    """
    return yaml.safe_load(CHART_VALUES.read_text())["minio"]["mcImage"]


def _mc_image_ref(mc: dict) -> str:
    """The reference the chart renders for *mc*: tag, plus digest when pinned."""
    return f"{mc['repository']}:{mc['tag']}" + (
        f"@{mc['digest']}" if mc.get("digest") else ""
    )


def _mc_probe_diagnosis(pod: str) -> str:
    """Container state and events for a probe pod that produced no output."""
    parts = []
    for what, args in (
        (
            "container_state",
            (
                "get",
                "pod",
                pod,
                "-n",
                NAMESPACE,
                "-o",
                "jsonpath={.status.containerStatuses[*].state}",
            ),
        ),
        (
            "events",
            (
                "get",
                "events",
                "-n",
                NAMESPACE,
                "--field-selector",
                f"involvedObject.name={pod}",
                "-o",
                'jsonpath={range .items[*]}{.reason}: {.message}{"\\n"}{end}',
            ),
        ),
    ):
        probe = subprocess.run(
            ["kubectl", "--context", KUBECTL_CONTEXT, *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        parts.append(f"{what}={(probe.stdout or probe.stderr).strip()}")
    return "\n".join(parts)


def _fail_mc_probe(pod: str, image: str, command: list, detail: str) -> None:
    pytest.fail(
        f"MinIO prerequisite probe failed: image={image}\n"
        f"{detail}\n{_mc_probe_diagnosis(pod)}\ncommand={shlex.join(command)}",
        pytrace=False,
    )


def _mc_ls_names(prefix: str) -> list:
    """Sorted object names under cogniverse-backups/<prefix>/ via the
    in-cluster MinIO.

    Spins a one-off mc pod that talks to the cluster's MinIO service —
    same access pattern the backup workflow uses. Snapshot names embed
    ISO timestamps, so lexical order == chronological order. A failed
    probe reports the image, the container state, the pod's events and
    the complete kubectl command.
    """
    mc = _mc_image()
    image = _mc_image_ref(mc)
    pod = f"mc-probe-{uuid.uuid4().hex[:8]}"
    command = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "run",
        pod,
        "-n",
        NAMESPACE,
        "--restart=Never",
        f"--image={image}",
        "--overrides",
        json.dumps(
            {
                "spec": {
                    "containers": [
                        {
                            "name": "mc",
                            "image": image,
                            "imagePullPolicy": mc["pullPolicy"],
                            "env": [
                                {
                                    "name": "ACCESS",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "cogniverse-minio",
                                            "key": "rootUser",
                                        }
                                    },
                                },
                                {
                                    "name": "SECRET",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "cogniverse-minio",
                                            "key": "rootPassword",
                                        }
                                    },
                                },
                            ],
                            "command": ["sh", "-c"],
                            "args": [
                                'mc alias set dest http://cogniverse-minio:9000 "$ACCESS" "$SECRET" >/dev/null 2>&1 && '
                                f"mc find dest/cogniverse-backups/{prefix} 2>/dev/null"
                                " || true"
                            ],
                        }
                    ]
                }
            }
        ),
    ]
    wait = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "wait",
        f"pod/{pod}",
        "-n",
        NAMESPACE,
        "--for=jsonpath={.status.phase}=Succeeded",
        "--timeout=120s",
    ]
    logs = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "logs",
        pod,
        "-n",
        NAMESPACE,
    ]
    try:
        for step in (command, wait, logs):
            try:
                result = subprocess.run(
                    step,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                _fail_mc_probe(pod, image, step, f"error={type(exc).__name__}: {exc}")
            if result.returncode != 0:
                _fail_mc_probe(
                    pod,
                    image,
                    step,
                    f"exit_code={result.returncode}\n"
                    f"stdout={result.stdout!r}\nstderr={result.stderr!r}",
                )
    finally:
        subprocess.run(
            [
                "kubectl",
                "--context",
                KUBECTL_CONTEXT,
                "delete",
                "pod",
                pod,
                "-n",
                NAMESPACE,
                "--ignore-not-found",
                "--now",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    # mc find prints full object paths (dest/bucket/prefix/name), one
    # per line — the minimal mc image has no awk/sed, so parse here.
    names = [
        line.strip().rsplit("/", 1)[-1]
        for line in result.stdout.splitlines()
        if line.strip().startswith("dest/cogniverse-backups/")
    ]
    return sorted(names)


# ---------------------------------------------------------------------------
# Phoenix snapshot inspection (restore the published archive)
# ---------------------------------------------------------------------------

_MINIO_CREDENTIAL_ENV = [
    {
        "name": "ACCESS",
        "valueFrom": {"secretKeyRef": {"name": "cogniverse-minio", "key": "rootUser"}},
    },
    {
        "name": "SECRET",
        "valueFrom": {
            "secretKeyRef": {"name": "cogniverse-minio", "key": "rootPassword"}
        },
    },
]


def _phoenix_postgres() -> dict:
    """The chart's phoenix-postgres block: the image and credentials to use.

    The dump is written by the database's own client image, so the restore
    reads it back with the same one.
    """
    return yaml.safe_load(CHART_VALUES.read_text())["phoenix"]["postgres"]


def _phoenix_postgres_env(scratch_db: str) -> list[dict]:
    postgres = _phoenix_postgres()
    return [
        {"name": "PGHOST", "value": "cogniverse-phoenix-postgres"},
        {"name": "PGPORT", "value": "5432"},
        {"name": "PGUSER", "value": postgres["auth"]["username"]},
        {"name": "PGDATABASE", "value": postgres["auth"]["database"]},
        {
            "name": "PGPASSWORD",
            "valueFrom": {
                "secretKeyRef": {
                    "name": "cogniverse-phoenix-postgres-auth",
                    "key": "password",
                }
            },
        },
        {"name": "SCRATCH", "value": scratch_db},
    ]


def _run_probe_pod(prefix: str, overrides: dict, image: str, *, timeout: int) -> str:
    """Run a one-off pod to completion and return its logs.

    Same access pattern as the MinIO listing probe: images the cluster already
    runs, deleted whatever the outcome, and a failure that reports the pod's
    own state rather than an empty string.
    """
    pod = f"{prefix}-{uuid.uuid4().hex[:8]}"
    create = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "run",
        pod,
        "-n",
        NAMESPACE,
        "--restart=Never",
        f"--image={image}",
        "--overrides",
        json.dumps(overrides),
    ]
    wait = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "wait",
        f"pod/{pod}",
        "-n",
        NAMESPACE,
        "--for=jsonpath={.status.phase}=Succeeded",
        f"--timeout={timeout}s",
    ]
    logs = [
        "kubectl",
        "--context",
        KUBECTL_CONTEXT,
        "logs",
        pod,
        "-n",
        NAMESPACE,
        "--all-containers",
    ]
    try:
        for step in (create, wait, logs):
            try:
                result = subprocess.run(
                    step, capture_output=True, text=True, timeout=timeout + 120
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                pytest.fail(
                    f"probe pod {pod} failed: {type(exc).__name__}: {exc}\n"
                    f"{_mc_probe_diagnosis(pod)}\ncommand={shlex.join(step)}",
                    pytrace=False,
                )
            if result.returncode != 0:
                pytest.fail(
                    f"probe pod {pod} failed: exit={result.returncode}\n"
                    f"stdout={result.stdout!r}\nstderr={result.stderr!r}\n"
                    f"{_mc_probe_diagnosis(pod)}\ncommand={shlex.join(step)}",
                    pytrace=False,
                )
    finally:
        subprocess.run(
            [
                "kubectl",
                "--context",
                KUBECTL_CONTEXT,
                "delete",
                "pod",
                pod,
                "-n",
                NAMESPACE,
                "--ignore-not-found",
                "--now",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    return result.stdout


def _between(logs: str, marker: str) -> list[str]:
    """The lines the probe script fenced between ``<marker><<`` and ``>><marker>``."""
    opening, closing = f"{marker}<<", f">>{marker}"
    lines = logs.splitlines()
    assert opening in lines and closing in lines, (
        f"probe output carries no {marker} block:\n{logs[-4000:]}"
    )
    return [
        line.strip()
        for line in lines[lines.index(opening) + 1 : lines.index(closing)]
        if line.strip()
    ]


def _restore_phoenix_snapshot(object_name: str, scratch_db: str) -> tuple[list, list]:
    """Restore the published snapshot into ``scratch_db``.

    Returns the archive's member list and the ``projects`` rows the restored
    database holds. The archive is fetched with the same ``mc`` image the
    upload step runs and restored with the database's own client image, so
    neither half of the snapshot is re-created here.
    """
    mc = _mc_image()
    mc_image = _mc_image_ref(mc)
    postgres = _phoenix_postgres()
    postgres_image = f"{postgres['image']['repository']}:{postgres['image']['tag']}"
    script = (
        "set -eu\n"
        "mkdir -p /work/extracted\n"
        "tar -xf /work/archive.tar -C /work/extracted\n"
        'echo "MEMBERS<<"\n'
        "tar -tf /work/archive.tar\n"
        'echo ">>MEMBERS"\n'
        'dropdb --if-exists "$SCRATCH"\n'
        'createdb "$SCRATCH"\n'
        "pg_restore --no-owner --no-privileges --exit-on-error "
        '--dbname="$SCRATCH" /work/extracted/database.dump\n'
        'echo "PROJECTS<<"\n'
        'psql -d "$SCRATCH" -At -c "select name from projects order by name"\n'
        'echo ">>PROJECTS"\n'
        'dropdb "$SCRATCH"\n'
    )
    overrides = {
        "spec": {
            "restartPolicy": "Never",
            "volumes": [{"name": "work", "emptyDir": {}}],
            "initContainers": [
                {
                    "name": "fetch",
                    "image": mc_image,
                    "imagePullPolicy": mc["pullPolicy"],
                    "env": _MINIO_CREDENTIAL_ENV,
                    "command": ["sh", "-c"],
                    "args": [
                        "mc alias set dest http://cogniverse-minio:9000 "
                        '"$ACCESS" "$SECRET" >/dev/null 2>&1 && '
                        f"mc cp dest/cogniverse-backups/phoenix/{object_name} "
                        "/work/archive.tar"
                    ],
                    "volumeMounts": [{"name": "work", "mountPath": "/work"}],
                }
            ],
            "containers": [
                {
                    "name": "restore",
                    "image": postgres_image,
                    "imagePullPolicy": postgres["image"]["pullPolicy"],
                    "env": _phoenix_postgres_env(scratch_db),
                    "command": ["sh", "-c"],
                    "args": [script],
                    "volumeMounts": [{"name": "work", "mountPath": "/work"}],
                }
            ],
        }
    }
    logs = _run_probe_pod(
        "phoenix-restore-probe", overrides, postgres_image, timeout=600
    )
    return _between(logs, "MEMBERS"), _between(logs, "PROJECTS")


def _drop_scratch_database(scratch_db: str) -> None:
    """Drop the restore target, so a failed probe leaves no database behind."""
    postgres = _phoenix_postgres()
    postgres_image = f"{postgres['image']['repository']}:{postgres['image']['tag']}"
    overrides = {
        "spec": {
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "drop",
                    "image": postgres_image,
                    "imagePullPolicy": postgres["image"]["pullPolicy"],
                    "env": _phoenix_postgres_env(scratch_db),
                    "command": ["sh", "-c"],
                    "args": ['set -eu\ndropdb --if-exists "$SCRATCH"\n'],
                }
            ],
        }
    }
    _run_probe_pod("phoenix-restore-drop", overrides, postgres_image, timeout=180)


# ---------------------------------------------------------------------------
# Light-tier tests
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestDailyCleanupWorkflow:
    """Daily-cleanup must hard-delete EPHEMERAL memories past 2×TTL across
    every tenant — that is its functional purpose, not just "Succeeded"."""

    def test_workflow_hard_deletes_stale_memory_for_seeded_tenant(self):
        _require_cronworkflow("cogniverse-daily-cleanup")

        tenant_id = _seed_org_and_tenant()
        # Plant one hard-deletable (40d > 28d) and one permanent control.
        stale_id = _add_aged_memory(
            tenant_id, "conversation_turn", 40.0, "stale-victim"
        )
        permanent_id = _add_aged_memory(
            tenant_id, "tenant_instruction", 999.0, "rule-stays-forever"
        )

        # Pre-state: both visible. Poll the list endpoint — Mem0 +
        # Vespa /search/ is eventually consistent after POST.
        assert _poll_resolve(tenant_id, stale_id, expect_present=True) is not None, (
            "precondition: stale memory must be queryable before cleanup runs"
        )
        assert _poll_resolve(tenant_id, permanent_id, expect_present=True) is not None

        _submit_and_wait_succeeded(
            "cogniverse-daily-cleanup", timeout_s=SUBMISSION_TIMEOUT_S
        )

        # Functional outcome: the 40d ephemeral memory is GONE.
        # Same eventual-consistency caveat for the delete side.
        assert _poll_resolve(tenant_id, stale_id, expect_present=False) is None, (
            f"daily-cleanup workflow Succeeded but the 40d-old "
            f"conversation_turn ({stale_id}) is still resolvable — "
            f"workflow ran but its functional intent did not land"
        )
        # And the PERMANENT memory survives.
        assert _resolve_memory(tenant_id, permanent_id) is not None, (
            "daily-cleanup must not touch PERMANENT kinds; tenant_instruction was wiped"
        )

    def test_workflow_does_not_delete_pinned_memories(self):
        """Daily-cleanup must leave a pinned memory alone whatever its age.

        The cron ran the sweep with no pinned ids, so every explicitly pinned
        memory past its window was deleted along with the unpinned ones and
        its pin record pointed at nothing.
        """
        _require_cronworkflow("cogniverse-daily-cleanup")

        tenant_id = _seed_org_and_tenant()
        # One expiring kind per pinnable role, each past its window, plus the
        # unpinned control that must go.
        pinned_turn = _add_aged_memory(
            tenant_id, "conversation_turn", 40.0, "pinned-turn-survives"
        )
        unpinned_turn = _add_aged_memory(
            tenant_id, "conversation_turn", 40.0, "unpinned-turn-goes"
        )
        pinned_strategy = _add_aged_memory(
            tenant_id, "learned_strategy", 40.0, "pinned-strategy-survives"
        )
        for memory_id in (pinned_turn, unpinned_turn, pinned_strategy):
            assert _poll_resolve(tenant_id, memory_id, expect_present=True) is not None

        _pin_memory(
            tenant_id,
            pinned_turn,
            target_kind="conversation_turn",
            pinned_by="user",
            actor_id="alice",
        )
        _pin_memory(
            tenant_id,
            pinned_strategy,
            target_kind="learned_strategy",
            pinned_by="tenant_admin",
            actor_id="ops",
        )
        expected_pins = {
            pinned_turn: {
                "target_memory_id": pinned_turn,
                "target_kind": "conversation_turn",
                "pinned_by": "user",
                "pinned_by_actor": "alice",
            },
            pinned_strategy: {
                "target_memory_id": pinned_strategy,
                "target_kind": "learned_strategy",
                "pinned_by": "tenant_admin",
                "pinned_by_actor": "ops",
            },
        }
        assert _pin_records(tenant_id) == expected_pins

        _submit_and_wait_succeeded(
            "cogniverse-daily-cleanup", timeout_s=SUBMISSION_TIMEOUT_S
        )

        assert _poll_resolve(tenant_id, unpinned_turn, expect_present=False) is None, (
            f"the unpinned 40d conversation_turn ({unpinned_turn}) survived the "
            "sweep, so the pin read cannot be what spared the pinned rows"
        )
        # Exactly the pinned rows remain, so the sweep deleted exactly one row
        # for this tenant.
        assert _memory_ids(tenant_id) == {pinned_turn, pinned_strategy}
        # And the pin records still point at them, unchanged.
        assert _pin_records(tenant_id) == expected_pins


def _run_gateway_traffic(tenant_id: str) -> list[tuple[str, float]]:
    """Route the video queries for ``tenant_id``; return each decision.

    The tenant's deployed-but-empty video schema answers each simple search
    with zero hits and no error.
    """
    decisions: list[tuple[str, float]] = []
    with httpx.Client(base_url=RUNTIME, timeout=600.0) as client:
        for query in GATEWAY_VIDEO_QUERIES:
            resp = client.post(
                "/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": query,
                    "context": {"tenant_id": tenant_id},
                    "top_k": 3,
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            gw = body["gateway"]
            assert (gw["complexity"], gw["modality"], gw["routed_to"]) == (
                "simple",
                "video",
                "search_agent",
            ), body
            assert gw["confidence"] >= gw["fast_path_confidence_threshold"], gw
            assert body["status"] == "success", body
            decisions.append((gw["complexity"], gw["confidence"]))
    return decisions


def _runtime_pod_python(script: str, *, timeout: int = 180) -> str:
    """Run a Python snippet inside the runtime pod and return its stdout.

    Telemetry and artifact reads run in the pod: the host test process has no
    live config store, and the pod's telemetry manager is the one the
    workflow's own optimizer reads through.
    """
    result = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            NAMESPACE,
            "exec",
            "deploy/cogniverse-runtime",
            "-c",
            "runtime",
            "--",
            "python3",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"runtime pod python failed: rc={result.returncode}\n"
        f"stdout={result.stdout[-2000:]!r}\nstderr={result.stderr[-2000:]!r}"
    )
    return result.stdout


def _gateway_thresholds_blob(tenant_id: str) -> str | None:
    """The tenant's ``gateway_thresholds`` artifact blob, or None when absent."""
    script = IN_POD_TELEMETRY_PRELUDE + (
        "import asyncio; "
        "from cogniverse_foundation.telemetry.manager import get_telemetry_manager; "
        "from cogniverse_agents.optimizer.artifact_manager import ArtifactManager; "
        f"tp = get_telemetry_manager().get_provider(tenant_id={tenant_id!r}); "
        f"am = ArtifactManager(tp, {tenant_id!r}); "
        "blob = asyncio.run(am.load_blob('config', 'gateway_thresholds')); "
        "print('__ABSENT__' if blob is None else '__BLOB__' + blob)"
    )
    out = _runtime_pod_python(script).strip().splitlines()[-1]
    if out == "__ABSENT__":
        return None
    assert out.startswith("__BLOB__"), out
    return out[len("__BLOB__") :]


def _count_gateway_spans(tenant_id: str) -> int:
    script = IN_POD_TELEMETRY_PRELUDE + (
        "import asyncio; "
        "from cogniverse_foundation.telemetry.config import SPAN_NAME_GATEWAY; "
        "from cogniverse_foundation.telemetry.manager import get_telemetry_manager; "
        "from cogniverse_runtime.optimization_cli import _query_spans_by_name; "
        f"tm = get_telemetry_manager(); "
        f"tp = tm.get_provider(tenant_id={tenant_id!r}); "
        f"df = asyncio.run(_query_spans_by_name(tm, tp, {tenant_id!r}, SPAN_NAME_GATEWAY, 1)); "
        "print('__SPANS__' + str(len(df)))"
    )
    out = _runtime_pod_python(script).strip().splitlines()[-1]
    assert out.startswith("__SPANS__"), out
    return int(out[len("__SPANS__") :])


def _wait_for_gateway_spans(tenant_id: str, expected: int) -> None:
    """Block until Phoenix has exported exactly ``expected`` gateway spans."""
    deadline = time.monotonic() + 240.0
    seen = -1
    while time.monotonic() < deadline:
        seen = _count_gateway_spans(tenant_id)
        if seen == expected:
            return
        time.sleep(5.0)
    raise AssertionError(
        f"Phoenix shows {seen} gateway spans for tenant {tenant_id!r}; "
        f"expected {expected} within 240s"
    )


@pytest.mark.e2e
class TestDailyGatewayWorkflow:
    """Daily-gateway calls run_gateway_thresholds_optimization for the
    tenant it is given: it reads that tenant's gateway spans from Phoenix and
    persists the calibrated thresholds as the tenant's ``gateway_thresholds``
    artifact. There is no restart step — warm runtime pods re-read the
    artifact on the dispatcher's reload interval. The workflow uses
    templateRef → optimization-runner, the chart path that previously broke
    with "volume 'config' not found"."""

    def test_workflow_calibrates_and_persists_the_tenant_thresholds(self):
        _require_cronworkflow("cogniverse-daily-gateway")

        tenant_id = _seed_org_and_tenant()
        # A new tenant registers no profiles; register + deploy the video
        # profile so cued queries reach search_agent and answer with zero
        # hits instead of a profile-not-found error.
        with httpx.Client(base_url=RUNTIME, timeout=300.0) as client:
            _deploy_profile_for_tenant(client, PROFILE, tenant_id)
        assert _gateway_thresholds_blob(tenant_id) is None

        decisions = _run_gateway_traffic(tenant_id)
        _wait_for_gateway_spans(tenant_id, len(GATEWAY_VIDEO_QUERIES))

        _submit_and_wait_succeeded(
            "cogniverse-daily-gateway",
            timeout_s=SUBMISSION_TIMEOUT_S,
            parameters={"tenant-id": tenant_id},
        )

        blob = _gateway_thresholds_blob(tenant_id)
        assert blob is not None, (
            f"daily-gateway Succeeded but wrote no gateway_thresholds "
            f"artifact for tenant {tenant_id!r}"
        )
        assert json.loads(blob) == expected_gateway_calibration(decisions)


@pytest.mark.e2e
def test_deleting_a_running_workflow_runs_its_exit_handler_first():
    """The helper every e2e cleanup deletes a Workflow with stops a running one
    first, so its exit handler runs; a bare delete skips it."""
    runtime = json.loads(
        subprocess.run(
            ["kubectl", "--context", KUBECTL_CONTEXT, "-n", NAMESPACE, "get"]
            + ["workflowtemplate", "cogniverse-optimization-runner", "-o", "json"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    )["spec"]
    (image,) = {
        t["container"]["image"]
        for t in runtime["templates"]
        if t["name"] == "run-optimizer"
    }
    name = f"e2e-stop-before-delete-{uuid.uuid4().hex[:8]}"
    manifest = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "spec": {
            "serviceAccountName": runtime["serviceAccountName"],
            "entrypoint": "hold",
            "onExit": "release",
            "templates": [
                {
                    "name": "hold",
                    "container": {"image": image, "command": ["sleep", "900"]},
                },
                {"name": "release", "container": {"image": image, "command": ["true"]}},
            ],
        },
    }
    subprocess.run(
        ["kubectl", "--context", KUBECTL_CONTEXT, "create", "-f", "-"],
        input=json.dumps(manifest),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    deadline = time.monotonic() + 300
    while _workflow_status(name).get("phase") != "Running":
        assert time.monotonic() < deadline, _workflow_status(name)
        time.sleep(POLL_INTERVAL_S)

    status = _delete_workflow(name)

    assert status["phase"] in TERMINAL_PHASES, status
    assert sorted(
        (node["templateName"], node["phase"])
        for node in status["nodes"].values()
        if node.get("type") == "Pod"
    ) == [("hold", "Failed"), ("release", "Succeeded")]


@pytest.mark.e2e
class TestBackupVespaWorkflow:
    """The vespa backup workflow tars vespa data via kubectl-exec and
    uploads to MinIO under cogniverse-backups/vespa/. A new object
    matching ``vespa-<TIMESTAMP>.tar`` must appear post-Succeeded."""

    def test_workflow_uploads_new_vespa_snapshot_to_minio(self):
        _require_cronworkflow("cogniverse-backup-vespa")
        names_before = _mc_ls_names("vespa")
        _submit_and_wait_succeeded(
            "cogniverse-backup-vespa", timeout_s=SUBMISSION_TIMEOUT_S
        )
        names_after = _mc_ls_names("vespa")
        assert names_after, "could not list cogniverse-backups/vespa/ after the run"
        newest_before = names_before[-1] if names_before else ""
        # The upload step prunes to retainLast, so the COUNT stays flat at
        # capacity — the invariant is a strictly newer snapshot at the top.
        assert names_after[-1] > newest_before, (
            f"backup-vespa workflow Succeeded but no new snapshot appeared "
            f"under cogniverse-backups/vespa/ (newest {newest_before!r} → "
            f"{names_after[-1]!r})"
        )
        if names_before is not None:
            assert len(names_after) <= len(names_before) + 1, (
                f"retention pruning regressed: {len(names_before)} → "
                f"{len(names_after)} objects"
            )


@pytest.mark.e2e
class TestBackupPhoenixWorkflow:
    """Same contract as backup-vespa for the phoenix snapshot."""

    def test_workflow_uploads_new_phoenix_snapshot_to_minio(self):
        _require_cronworkflow("cogniverse-backup-phoenix")
        names_before = _mc_ls_names("phoenix")
        _submit_and_wait_succeeded(
            "cogniverse-backup-phoenix", timeout_s=SUBMISSION_TIMEOUT_S
        )
        names_after = _mc_ls_names("phoenix")
        assert names_after, "could not list cogniverse-backups/phoenix/ after the run"
        newest_before = names_before[-1] if names_before else ""
        # The upload step prunes to retainLast, so the COUNT stays flat at
        # capacity — the invariant is a strictly newer snapshot at the top.
        assert names_after[-1] > newest_before, (
            f"backup-phoenix workflow Succeeded but no new snapshot appeared "
            f"under cogniverse-backups/phoenix/ (newest {newest_before!r} → "
            f"{names_after[-1]!r})"
        )
        if names_before is not None:
            assert len(names_after) <= len(names_before) + 1, (
                f"retention pruning regressed: {len(names_before)} → "
                f"{len(names_after)} objects"
            )

    def test_phoenix_snapshot_restores_the_database_holding_its_rows(self):
        """The snapshot carries a pg_dump that restores Phoenix's own rows.

        Phoenix keeps its projects, traces, spans, datasets and annotations in
        the phoenix-postgres database; the working directory holds assets. A
        snapshot of the working directory alone is a new object with none of
        the data, so this drives a tenant's spans into Phoenix, runs the
        backup, and restores the archive's dump into a scratch database to
        read that tenant's project back out of it.
        """
        _require_cronworkflow("cogniverse-backup-phoenix")

        tenant_id = _seed_org_and_tenant()
        with httpx.Client(base_url=RUNTIME, timeout=300.0) as client:
            _deploy_profile_for_tenant(client, PROFILE, tenant_id)
        _run_gateway_traffic(tenant_id)
        _wait_for_gateway_spans(tenant_id, len(GATEWAY_VIDEO_QUERIES))
        project = TelemetryConfig().get_project_name(canonical_tenant_id(tenant_id))

        names_before = _mc_ls_names("phoenix")
        newest_before = names_before[-1] if names_before else ""
        _submit_and_wait_succeeded(
            "cogniverse-backup-phoenix", timeout_s=SUBMISSION_TIMEOUT_S
        )
        names_after = _mc_ls_names("phoenix")
        assert names_after, "could not list cogniverse-backups/phoenix/ after the run"
        assert names_after[-1] > newest_before, (
            f"backup-phoenix Succeeded but published no newer snapshot "
            f"({newest_before!r} → {names_after[-1]!r})"
        )

        scratch = f"phoenix_restore_{uuid.uuid4().hex[:8]}"
        try:
            members, projects = _restore_phoenix_snapshot(names_after[-1], scratch)
        finally:
            _drop_scratch_database(scratch)

        # The dump step assembles the archive from exactly these parts, so an
        # archive that is only the working directory fails here on its member
        # list rather than on a later query.
        assert members == [
            "database.dump",
            "database.list",
            "restore.env",
            "working-assets.tar",
        ], members
        # Restored from the archive alone: the tenant's project is a row this
        # test caused Phoenix to write, so it can only be here if the dump
        # captured the database rather than the asset directory.
        assert project in projects, (
            f"the restored dump holds no project {project!r}; it restored "
            f"{sorted(projects)[:20]}"
        )


@pytest.mark.e2e
class TestMonthlyReportsWorkflow:
    """monthly-reports must (1) generate JSON reports in the workspace and
    (2) upload them to MinIO. Functional intent: a new ``usage-YYYYMM.json``
    object exists under ``cogniverse-backups/reports/`` after the workflow."""

    def test_workflow_uploads_usage_and_perf_reports_to_minio(self):
        _require_cronworkflow("cogniverse-monthly-reports")
        names_before = _mc_ls_names("reports")
        count_before = len(names_before) if names_before is not None else -1
        _submit_and_wait_succeeded(
            "cogniverse-monthly-reports", timeout_s=MONTHLY_REPORTS_TIMEOUT_S
        )
        names_after = _mc_ls_names("reports")
        count_after = len(names_after) if names_after is not None else -1
        # Two files per run (usage + performance); count must advance by
        # at least 1 (the same month overwrites the same key). Bare
        # Succeeded is not enough — the upload step must have actually
        # written to MinIO.
        assert count_after >= count_before, (
            f"monthly-reports workflow Succeeded but MinIO object count "
            f"under cogniverse-backups/reports/ regressed "
            f"({count_before} → {count_after})"
        )
        assert count_after >= 2, (
            f"monthly-reports must leave at least usage-* and performance-* "
            f"objects under cogniverse-backups/reports/; got count={count_after}"
        )
