"""Memory QoS and the RAM budget the rendered workloads may actually take.

Kubernetes schedules on ``requests`` and kills on ``limits``. A container
whose request is below its limit is Burstable: the scheduler places it as if
it needed the request, and the kernel then has to find the difference when it
takes the limit. Summed across a chart, that difference is memory the node
promised twice.

On this host the arithmetic is unforgiving, because the GPU pool is carved
out of the same system RAM as the pods: ``test_gpu_memory_budget`` reserves a
fixed share for cluster services and hands the rest to the model fractions.
That reservation is only true if the cluster services cannot exceed it, which
is what ``requests == limits`` buys.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.charts.test_gpu_memory_budget import RESERVED_GIB, SYSTEM_RAM_GIB
from tests.fixtures.chart_models import OPT_IN_TEXT_MODELS
from tests.utils.release_memory import quantity_cores as _quantity_cores
from tests.utils.release_memory import quantity_gib as _quantity_gib
from tests.utils.release_memory import scheduled_cores as _scheduled_cores
from tests.utils.release_memory import scheduled_memory_gib as _scheduled_memory_gib
from tests.utils.release_memory import workload_requests_gib as _workload_requests_gib

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"

# Workload kinds whose pods are resident for the life of the release. Jobs and
# CronJobs are transient and are budgeted by the slack term instead.
RESIDENT_KINDS = {"Deployment", "StatefulSet", "DaemonSet"}


pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


def _render(*extra: str) -> list[dict]:
    command = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "-f",
        str(CHART_PATH / "values.rocm.yaml"),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
    ]
    command.extend(extra)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"helm template failed (exit {result.returncode}):\n{result.stderr}"
    )
    return [d for d in yaml.safe_load_all(result.stdout) if d]


def _resident_containers(documents: list[dict]) -> list[tuple[str, str, dict]]:
    """Every container of every resident workload, with its owning names."""
    containers = []
    for document in documents:
        if document.get("kind") not in RESIDENT_KINDS:
            continue
        name = document["metadata"]["name"]
        spec = document["spec"]["template"]["spec"]
        for container in spec.get("initContainers", []) + spec["containers"]:
            containers.append((name, container["name"], container))
    return containers


def _inference_workloads(documents: list[dict]) -> set[str]:
    """The resident workloads the chart labels as inference services."""
    return {
        document["metadata"]["name"]
        for document in documents
        if document.get("kind") in RESIDENT_KINDS
        and (document["metadata"].get("labels") or {})
        .get("app.kubernetes.io/component", "")
        .startswith("inference-")
    }


def test_inference_workloads_are_found_by_their_component_label():
    """Any workload labelled inference-<service> is an inference workload,
    whatever its name; a job or an unlabelled workload is not."""

    def workload(kind: str, name: str, component: str | None) -> dict:
        labels = {"app.kubernetes.io/component": component} if component else {}
        return {"kind": kind, "metadata": {"name": name, "labels": labels}}

    documents = [
        workload("Deployment", "cogniverse-new-embedder", "inference-new_embedder"),
        workload("StatefulSet", "cogniverse-vllm-thing", "inference-vllm_thing"),
        workload("Deployment", "cogniverse-runtime", "runtime"),
        workload("Deployment", "cogniverse-unlabelled", None),
        workload("Job", "cogniverse-warm", "inference-warm"),
    ]

    assert _inference_workloads(documents) == {
        "cogniverse-new-embedder",
        "cogniverse-vllm-thing",
    }


def test_every_resident_container_reserves_the_memory_it_may_take():
    """No resident container may request less memory than its limit.

    CPU is deliberately left burstable: exceeding a CPU limit throttles the
    container, and the limits sum to more cores than the node has, so
    reserving them would make the release unschedulable. Exceeding a memory
    limit kills the container, and memory the scheduler handed out twice is
    memory the kernel has to find under pressure.
    """
    documents = _render()
    containers = _resident_containers(documents)
    assert containers, "render produced no resident containers"

    burstable = []
    for workload, container_name, container in containers:
        resources = container.get("resources") or {}
        requests = resources.get("requests") or {}
        limits = resources.get("limits") or {}
        if requests.get("memory") != limits.get("memory"):
            burstable.append(
                f"{workload}/{container_name}: "
                f"requests={requests.get('memory')} "
                f"limits={limits.get('memory')}"
            )

    assert burstable == [], (
        "resident containers request less memory than they may take; the "
        "scheduler places them on requests and the kernel must find the "
        "limits:\n  " + "\n  ".join(burstable)
    )


def test_cluster_service_limits_stay_within_the_gpu_budget_reservation():
    """The GPU budget's cluster-service reservation must cover what they may take.

    ``test_gpu_memory_budget`` subtracts a fixed cluster-services figure from
    system RAM before handing the remainder to the model fractions. That
    figure was the summed memory *requests*; once requests equal limits it is
    the whole commitment. If the cluster services can exceed it, the pool
    arithmetic is wrong by the difference and the model fractions are
    oversubscribed against the same RAM.
    """
    documents = _render()
    reserved = RESERVED_GIB["cluster services"]
    inference = _inference_workloads(documents)

    total = 0.0
    breakdown = []
    for workload, container_name, container in _resident_containers(documents):
        if workload in inference:
            continue
        limit = _quantity_gib(
            ((container.get("resources") or {}).get("limits") or {}).get("memory")
        )
        total += limit
        breakdown.append(f"{workload}/{container_name}={limit:.2f}Gi")

    assert total <= reserved, (
        f"cluster-service memory limits sum to {total:.2f}Gi but "
        f"test_gpu_memory_budget reserves {reserved}Gi for them; the GPU "
        f"pool arithmetic is oversubscribed by {total - reserved:.2f}Gi.\n  "
        + "\n  ".join(sorted(breakdown))
    )


def test_vespa_container_env_sets_only_the_jvm_heaps_the_launchers_read():
    """The vespa container's env is exactly the variables its launchers read.

    ``just-run-configproxy`` reads ``VESPA_CONFIGPROXY_JVMARGS`` and
    ``just-start-configserver`` reads ``VESPA_CONFIGSERVER_JVMARGS``; the
    template derives ``VESPA_CONFIGSERVERS``. Nothing in the image reads any
    other name, so an extra entry is a heap setting that never takes effect.

    The proxy caches every config it has served (76 MiB live after a full GC
    at 180 schemas) and Vespa's 128 MiB default exits on one activation's
    burst. The config server holds the active model (93 MiB live at 180
    schemas) and its 2 GiB ceiling ran the full sweep without a full GC.
    """
    documents = _render()
    statefulset = next(
        document
        for document in documents
        if document.get("kind") == "StatefulSet"
        and document["metadata"]["name"] == "cogniverse-vespa"
    )
    (vespa,) = statefulset["spec"]["template"]["spec"]["containers"]
    env = {entry["name"]: entry["value"] for entry in vespa["env"]}

    assert env == {
        "VESPA_CONFIGSERVERS": (
            "cogniverse-vespa-0.cogniverse-vespa.default.svc.cluster.local"
        ),
        "VESPA_CONFIGPROXY_JVMARGS": "-Xmx512m",
        "VESPA_CONFIGSERVER_JVMARGS": "-Xmx2g",
    }


def test_every_container_reading_the_config_can_authenticate_to_inference():
    """A container that mounts the config must be able to call what it names.

    ``cogniverse-config`` carries the inference endpoints, and under Modal
    serving those reject unauthenticated requests. A process that constructs
    Mem0 runs the two Vespa schema deploys inside ``initialize`` *before* the
    line that raises on the missing key, so every retry re-runs both deploys
    until the liveness probe kills the pod.

    Derived from the render, not a restated list, so a new container that
    mounts the config without the bearer fails here.
    """
    documents = _render()
    offenders = []
    for document in documents:
        if document.get("kind") not in RESIDENT_KINDS:
            continue
        workload = document["metadata"]["name"]
        spec = document["spec"]["template"]["spec"]
        mounts_config = any(
            (volume.get("configMap") or {}).get("name") == "cogniverse-config"
            for volume in spec.get("volumes", [])
        )
        if not mounts_config:
            continue
        for container in spec["containers"]:
            names = {entry["name"] for entry in container.get("env", [])}
            if "COGNIVERSE_INFERENCE_API_KEY" not in names:
                offenders.append(f"{workload}/{container['name']}")
    assert offenders == [], (
        "containers mount cogniverse-config (which names the inference "
        f"endpoints) but cannot authenticate to them: {sorted(offenders)}"
    )


def _render_as_deployed(*extra: str) -> list[dict]:
    """Render the overlay stack the k3d deploy path actually applies.

    ``_render`` above takes the device overlay alone, which is enough for the
    QoS shape but not for the budget: values.k3s.yaml is what sets the replica
    counts the scheduler multiplies by.
    """
    command = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "-f",
        str(CHART_PATH / "values.k3s.yaml"),
        "-f",
        str(CHART_PATH / "values.rocm.yaml"),
    ]
    for values in extra:
        command.extend(["-f", str(CHART_PATH / values)])
    command.extend(["--set", "runtime.qualityMonitor.tenantId=test-tenant"])
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"helm template failed (exit {result.returncode}):\n{result.stderr}"
    )
    return [d for d in yaml.safe_load_all(result.stdout) if d]


def _rollouts(documents: list[dict]) -> dict[str, dict | None]:
    return {
        document["metadata"]["name"]: document["spec"].get("strategy")
        for document in documents
        if document.get("kind") == "Deployment"
    }


def _surging(rollouts: dict[str, dict | None]) -> list[str]:
    """Deployments whose rollout starts a new pod before stopping an old one.

    Kubernetes defaults an absent strategy to RollingUpdate with a 25% surge,
    which rounds up to one extra pod at any replica count.
    """
    offenders = []
    for name, strategy in rollouts.items():
        if strategy is not None and strategy.get("type") == "Recreate":
            continue
        surge = ((strategy or {}).get("rollingUpdate") or {}).get("maxSurge", "25%")
        if surge != 0:
            offenders.append(f"{name}: maxSurge={surge!r}")
    return sorted(offenders)


def test_single_node_rollouts_need_no_room_beyond_the_release():
    """On the single-node overlay every Deployment rolls without a surge pod.

    The overlay reserves the node to within a few GiB, so a surge pod sits
    Pending and the rollout never completes while the old pod keeps serving
    the previous image. Derived from the render, so a new Deployment that
    keeps the Kubernetes default fails here.
    """
    rollouts = _rollouts(_render_as_deployed())

    assert _surging(rollouts) == []
    assert {name: s for name, s in rollouts.items() if s["type"] != "Recreate"} == {
        "cogniverse-ingestor": {
            "type": "RollingUpdate",
            "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1},
        },
        "cogniverse-web": {
            "type": "RollingUpdate",
            "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1},
        },
    }


def test_surging_rollouts_are_caught():
    """The detector fires on the Kubernetes default and on an explicit surge."""
    assert _surging(
        {
            "a": None,
            "b": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 1}},
            "c": {"type": "RollingUpdate", "rollingUpdate": {"maxUnavailable": 1}},
            "d": {"type": "Recreate"},
            "e": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 0}},
        }
    ) == ["a: maxSurge='25%'", "b: maxSurge=1", "c: maxSurge='25%'"]


def test_multi_node_rollouts_keep_the_kubernetes_default():
    """Without the single-node overlay, web and the ingestor surge as usual."""
    rollouts = _rollouts(_render())

    assert (rollouts["cogniverse-web"], rollouts["cogniverse-ingestor"]) == (None, None)


def test_modal_llm_serving_fits_the_host_the_overlay_targets():
    """The deployed release must fit the node, or nothing schedules.

    Requests are what the scheduler places on, so a release whose requests
    exceed the node does not degrade -- it wedges. The pods that do fit are
    bound and hold their reservations while the ones that do not sit Pending,
    and because the startup gate chain makes the later pods wait on an earlier
    one, a single unplaceable pod at the head strands every pod behind it.
    """
    total = _scheduled_memory_gib(_render_as_deployed("values.modal-llm.yaml"))

    assert total == 86.125, (
        f"resident memory requests under Modal chat serving are {total:.2f}Gi, "
        "not the pinned 86.125Gi"
    )
    assert total <= SYSTEM_RAM_GIB, (
        f"the release requests {total:.2f}Gi but the host has "
        f"{SYSTEM_RAM_GIB}Gi; it cannot schedule"
    )


def test_local_chat_serving_fits_this_host_and_modal_returns_the_student():
    """Serving the chat models locally fits this host; the Modal overlay
    returns the student's 24Gi (the teacher is on demand and holds nothing
    while idle). values.modal-llm.yaml states that figure in prose; this
    checks it against the render.
    """
    local = _scheduled_memory_gib(_render_as_deployed())
    modal = _scheduled_memory_gib(_render_as_deployed("values.modal-llm.yaml"))

    assert round(local - modal, 2) == 24.00, (
        f"the Modal overlay returns {local - modal:.2f}Gi, not the 24Gi its "
        "own header claims"
    )
    assert local == 110.125, (
        f"resident memory requests under local chat serving are {local:.2f}Gi, "
        "not the pinned 110.125Gi"
    )
    assert local <= SYSTEM_RAM_GIB


# One runtime process at its measured peak: the dev cluster runtime pod's
# cgroup high-water mark while it served from a single process.
RUNTIME_PROCESS_PEAK_GIB = 1.84
# The runtime_cli process that supervises the workers (measured RSS).
RUNTIME_SUPERVISOR_GIB = 0.1
PROD_SECRETS = (
    "--set",
    "minio.rootPassword=overlay-secret",
    "--set",
    "openshell.server.sshHandshakeSecret=overlay-secret",
    "--set",
    "phoenix.postgres.auth.password=overlay-secret",
    "--set",
    "redis.auth.password=overlay-secret",
)


def _runtime_workers_and_limit_gib(documents: list[dict]) -> tuple[int, float]:
    containers = [
        container
        for workload, name, container in _resident_containers(documents)
        if (workload, name) == ("cogniverse-runtime", "runtime")
    ]
    assert len(containers) == 1, containers
    env = {item["name"]: item.get("value") for item in containers[0]["env"]}
    limit = _quantity_gib(containers[0]["resources"]["limits"]["memory"])
    return int(env["UVICORN_WORKERS"]), limit


def _runtime_memory_needed_gib(workers: int) -> float:
    supervisor = RUNTIME_SUPERVISOR_GIB if workers > 1 else 0.0
    return workers * RUNTIME_PROCESS_PEAK_GIB + supervisor


@pytest.mark.parametrize(
    "stack, render, expected",
    [
        ("base", lambda: _render(), (1, 3.0)),
        ("k3s", lambda: _render_as_deployed(), (4, 8.0)),
        (
            "prod",
            lambda: _render("-f", str(CHART_PATH / "values.prod.yaml"), *PROD_SECRETS),
            (1, 3.0),
        ),
    ],
    ids=["base", "k3s", "prod"],
)
def test_the_runtime_memory_limit_holds_every_worker_process(stack, render, expected):
    """Every uvicorn worker is a full copy of the runtime, so the container's
    memory limit must hold that many peaks or the kernel kills the pod."""
    workers, limit = _runtime_workers_and_limit_gib(render())

    assert (workers, limit) == expected, stack
    assert _runtime_memory_needed_gib(workers) <= limit, stack


def test_more_workers_than_the_limit_holds_are_caught():
    """Two workers in the base chart's 3Gi need 3.78Gi."""
    workers, limit = _runtime_workers_and_limit_gib(
        _render("--set", "runtime.workers=2")
    )

    assert (workers, limit) == (2, 3.0)
    assert round(_runtime_memory_needed_gib(workers), 2) == 3.78
    assert _runtime_memory_needed_gib(workers) > limit


# The e2e cluster's own additions on top of the shipped k3s + rocm values:
# the face service its corpus needs (2Gi under values.rocm.yaml).
E2E_ADDED_GIB = 2.0
E2E_ADDED_VALUES = {"inference": {"face_embed": {"enabled": True}}}
# What the k3s system pods request on the e2e node: coredns and
# metrics-server, 70Mi and 100m each (k3s v1.30.6).
K3S_SYSTEM_GIB = 140 / 1024
K3S_SYSTEM_CORES = 0.2
# The e2e node's allocatable CPU.
NODE_CORES = 32.0


def _render_overlays(*files: str, set_args: tuple[str, ...] = ()) -> list[dict]:
    command = ["helm", "template", "cogniverse", str(CHART_PATH)]
    for name in files:
        command += ["-f", str(name)]
    command += set_args
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return [d for d in yaml.safe_load_all(result.stdout) if d]


def _runner_templates(documents: list[dict]) -> dict[str, dict]:
    (runner,) = [
        d
        for d in documents
        if d["kind"] == "WorkflowTemplate"
        and d["metadata"]["name"] == "cogniverse-optimization-runner"
    ]
    return {t["name"]: t for t in runner["spec"]["templates"]}


def _teacher_run_swap_gib(documents: list[dict]) -> tuple[float, float]:
    """(stopped, started): the memory requests of the deployments
    make-room-for-teacher scales to 0 at their rendered replica counts, and of
    the teacher it scales up at the count it names."""
    deployments = {
        d["metadata"]["name"]: d for d in documents if d["kind"] == "Deployment"
    }
    stopped = started = 0.0
    for group in _runner_templates(documents)["make-room-for-teacher"]["steps"]:
        for step in group:
            if step["template"] != "scale-deployment":
                continue
            scale = {p["name"]: p["value"] for p in step["arguments"]["parameters"]}
            deployment = deployments[scale["deployment"]]
            if scale["replicas"] == "0":
                stopped += _workload_requests_gib([deployment])[scale["deployment"]]
            else:
                scaled = {
                    **deployment,
                    "spec": {**deployment["spec"], "replicas": int(scale["replicas"])},
                }
                started += _workload_requests_gib([scaled])[scale["deployment"]]
    return stopped, started


def _trainer_gib(documents: list[dict]) -> float:
    """The GPU run trainer's memory request, as the WorkflowTemplate renders
    it; it runs in place of a workflow step while the paused services are
    stopped."""
    trainer = _runner_templates(documents)["run-trainer"]
    return _quantity_gib(trainer["container"]["resources"]["requests"]["memory"])


def _step(documents: list[dict]) -> tuple[float, float]:
    """One optimization workflow step's (GiB, cores) request, as the
    WorkflowTemplate renders run-optimizer."""
    step = _runner_templates(documents)["run-optimizer"]
    requests = step["container"]["resources"]["requests"]
    return _quantity_gib(requests["memory"]), _quantity_cores(requests["cpu"])


def _host_budget(
    total: float, trainer: float, step: float, swap: tuple[float, float]
) -> dict:
    """A GPU run stops what a teacher run stops and starts the trainer in
    place of the teacher and the workflow step."""
    stopped, teacher = swap
    resident = total + E2E_ADDED_GIB + K3S_SYSTEM_GIB
    return {
        "serving": resident + step,
        "teacher run": resident - stopped + teacher + step,
        "router run": resident - stopped + trainer,
    }


def test_this_host_runs_the_release_a_workflow_step_and_a_teacher_run():
    documents = _render_overlays(
        CHART_PATH / "values.k3s.yaml", CHART_PATH / "values.rocm.yaml"
    )
    total = _scheduled_memory_gib(documents)
    step_gib, _ = _step(documents)
    swap = _teacher_run_swap_gib(documents)
    budget = _host_budget(total, _trainer_gib(documents), step_gib, swap)

    assert (total, _trainer_gib(documents), step_gib) == (110.125, 5813 / 1024, 0.75)
    # vllm_llm_pro 20Gi, vllm_asr 6Gi, pplx_page_embed 6Gi and two 2Gi
    # ingestors stop; the 24Gi teacher starts.
    assert swap == (36.0, 24.0)
    assert {name: round(gib, 3) for name, gib in budget.items()} == {
        "serving": 113.012,
        "teacher run": 101.012,
        "router run": 81.938,
    }
    assert max(budget.values()) <= SYSTEM_RAM_GIB


@pytest.mark.parametrize(
    ("switched_on", "serving_gib", "fits"),
    [
        (("denseon",), 119.012, True),
        (("colbert_pylate",), 116.262, True),
        (("code_colbert_pylate",), 115.012, True),
        (OPT_IN_TEXT_MODELS, 124.262, False),
    ],
    ids=["denseon", "colbert_pylate", "code_colbert_pylate", "all"],
)
def test_this_host_runs_any_one_opt_in_text_model_but_not_all_three(
    switched_on, serving_gib, fits
):
    """With the chat models local, serving plus one workflow step leaves room
    for one opt-in text model at a time."""
    documents = _render_overlays(
        CHART_PATH / "values.k3s.yaml",
        CHART_PATH / "values.rocm.yaml",
        set_args=tuple(
            argument
            for name in switched_on
            for argument in ("--set", f"inference.{name}.enabled=true")
        ),
    )
    budget = _host_budget(
        _scheduled_memory_gib(documents),
        _trainer_gib(documents),
        _step(documents)[0],
        _teacher_run_swap_gib(documents),
    )

    assert round(budget["serving"], 3) == serving_gib
    assert (budget["serving"] <= SYSTEM_RAM_GIB) is fits


def test_this_host_has_the_cpu_for_serving_and_a_workflow_step(tmp_path):
    """The scheduler places on CPU requests too: serving plus one optimizer
    step must fit the node's cores, or every step waits Pending."""
    added = tmp_path / "e2e.yaml"
    added.write_text(yaml.safe_dump(E2E_ADDED_VALUES))
    documents = _render_overlays(
        CHART_PATH / "values.k3s.yaml", CHART_PATH / "values.rocm.yaml", added
    )
    serving = _scheduled_cores(documents) + K3S_SYSTEM_CORES
    _, step_cores = _step(documents)

    assert (round(serving, 2), step_cores) == (27.7, 1.0)
    assert serving + step_cores <= NODE_CORES


def test_a_trainer_past_the_host_is_caught(tmp_path):
    grown = tmp_path / "trainer.yaml"
    grown.write_text(
        yaml.safe_dump(
            {
                "argo": {
                    "optimization": {
                        "gpuRun": {
                            "resources": {
                                "limits": {"memory": "160Gi"},
                                "requests": {"memory": "160Gi"},
                            }
                        }
                    }
                }
            }
        )
    )
    documents = _render_overlays(
        CHART_PATH / "values.k3s.yaml", CHART_PATH / "values.rocm.yaml", grown
    )

    budget = _host_budget(
        _scheduled_memory_gib(documents),
        _trainer_gib(documents),
        _step(documents)[0],
        _teacher_run_swap_gib(documents),
    )

    assert round(budget["router run"], 3) == 236.262
    assert budget["router run"] > SYSTEM_RAM_GIB


def test_an_overlay_past_the_host_is_caught(tmp_path):
    grown = tmp_path / "grown.yaml"
    grown.write_text(
        yaml.safe_dump(
            {
                "vespa": {
                    "resources": {
                        "limits": {"memory": "24Gi"},
                        "requests": {"memory": "24Gi"},
                    }
                }
            }
        )
    )
    documents = _render_overlays(
        CHART_PATH / "values.k3s.yaml", CHART_PATH / "values.rocm.yaml", grown
    )
    total = _scheduled_memory_gib(documents)
    budget = _host_budget(
        total, 12.0, _step(documents)[0], _teacher_run_swap_gib(documents)
    )

    assert total == 120.625
    assert {name: round(gib, 3) for name, gib in budget.items()} == {
        "serving": 123.512,
        "teacher run": 111.512,
        "router run": 98.762,
    }
    assert max(budget.values()) > SYSTEM_RAM_GIB


# Memory the Vespa pod's services other than the search process hold
# (container JVM 2.01, config server 0.59, config proxy, cluster controller,
# metrics, logserver and distributor 1.05), measured on cogniverse-vespa-0
# 2026-11-24; the search process's feed-block limit counts only itself
# against the whole pod.
VESPA_OTHER_SERVICES_GIB = 3.65
# Room above the block for feed-time spikes and config-server heap growth.
VESPA_FEED_BLOCK_MARGIN_GIB = 1.0


def _vespa_memory_limit_gib(documents: list[dict]) -> float:
    (vespa,) = [
        d
        for d in documents
        if d["kind"] == "StatefulSet" and d["metadata"]["name"] == "cogniverse-vespa"
    ]
    (container,) = vespa["spec"]["template"]["spec"]["containers"]
    return _quantity_gib(container["resources"]["limits"]["memory"])


def _room_above_the_feed_block_gib(limit_gib: float) -> float:
    from cogniverse_vespa.vespa_schema_manager import FEED_BLOCK_MEMORY_LIMIT

    return limit_gib * (1 - FEED_BLOCK_MEMORY_LIMIT) - (
        VESPA_OTHER_SERVICES_GIB + VESPA_FEED_BLOCK_MARGIN_GIB
    )


# Every values stack a deployment ships with, the Vespa pod limit it renders
# and the room that leaves above the feed block. The CUDA overlay deploys no
# chat student, so it ships with the Modal LLM overlay.
VESPA_STACKS = {
    "base": ((), 13.5, 0.075),
    "prod": (("values.prod.yaml",), 13.5, 0.075),
    "cpu": (("values.cpu.yaml",), 13.5, 0.075),
    "cuda+modal-llm": (("values.cuda.yaml", "values.modal-llm.yaml"), 13.5, 0.075),
    "rocm": (("values.rocm.yaml",), 13.5, 0.075),
    "k3s": (("values.k3s.yaml",), 16.0, 0.95),
    "k3s+cpu": (("values.k3s.yaml", "values.cpu.yaml"), 16.0, 0.95),
    "k3s+cuda+modal-llm": (
        ("values.k3s.yaml", "values.cuda.yaml", "values.modal-llm.yaml"),
        16.0,
        0.95,
    ),
    "k3s+rocm": (("values.k3s.yaml", "values.rocm.yaml"), 13.5, 0.075),
    "k3s+rocm+modal-llm": (
        ("values.k3s.yaml", "values.rocm.yaml", "values.modal-llm.yaml"),
        13.5,
        0.075,
    ),
}


@pytest.mark.parametrize("stack", sorted(VESPA_STACKS))
def test_the_index_refuses_feeds_before_its_pod_runs_out_of_memory(stack):
    """Vespa blocks feeding when its search process reaches
    FEED_BLOCK_MEMORY_LIMIT of the pod limit; the rest of the pod must hold
    every other Vespa service plus the margin, or the pod is killed first."""
    overlays, expected_limit, expected_room = VESPA_STACKS[stack]
    documents = _render_overlays(
        *(CHART_PATH / name for name in overlays),
        set_args=("--set", "runtime.qualityMonitor.tenantId=test-tenant")
        + PROD_SECRETS,
    )
    limit = _vespa_memory_limit_gib(documents)

    assert limit == expected_limit
    assert round(_room_above_the_feed_block_gib(limit), 3) == expected_room


def test_a_vespa_pod_too_small_for_the_feed_block_is_caught(tmp_path):
    override = tmp_path / "vespa-12gi.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "vespa": {
                    "resources": {
                        "limits": {"memory": "12Gi"},
                        "requests": {"memory": "12Gi"},
                    }
                }
            }
        )
    )
    limit = _vespa_memory_limit_gib(
        _render_overlays(
            CHART_PATH / "values.k3s.yaml", CHART_PATH / "values.rocm.yaml", override
        )
    )

    assert limit == 12.0
    assert round(_room_above_the_feed_block_gib(limit), 3) == -0.45
