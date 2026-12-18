"""What a rendered release asks the scheduler for, on synthetic manifests."""

from tests.utils.release_memory import (
    quantity_cores,
    scheduled_cores,
    scheduled_memory_gib,
    workload_requests_gib,
)


def _workload(kind, name, replicas, containers, init=()):
    def c(gib):
        return {"resources": {"requests": {"memory": gib}}}

    doc = {
        "kind": kind,
        "metadata": {"name": name},
        "spec": {
            "template": {
                "spec": {
                    "containers": [c(g) for g in containers],
                    "initContainers": [c(g) for g in init],
                }
            }
        },
    }
    if replicas is not None:
        doc["spec"]["replicas"] = replicas
    return doc


def test_each_workload_reserves_its_pod_times_its_replicas():
    documents = [
        _workload("Deployment", "on-demand", 0, ["20Gi"]),
        _workload("Deployment", "two", 2, ["1536Mi", "512Mi"]),
        _workload("Deployment", "heavy-init", 1, ["1Gi"], init=["3Gi", "2Gi"]),
        _workload("StatefulSet", "unstated", None, ["12Gi"]),
        _workload("DaemonSet", "daemon", None, ["256Mi"]),
        {"kind": "Service", "metadata": {"name": "svc"}},
    ]

    assert workload_requests_gib(documents) == {
        "on-demand": 0.0,
        "two": 4.0,
        "heavy-init": 3.0,
        "unstated": 12.0,
        "daemon": 0.25,
    }
    assert scheduled_memory_gib(documents) == 19.25


def _cpu_workload(kind, name, replicas, containers, init=()):
    def c(cores):
        return {"resources": {"requests": {"cpu": cores}}}

    doc = {
        "kind": kind,
        "metadata": {"name": name},
        "spec": {
            "template": {
                "spec": {
                    "containers": [c(n) for n in containers],
                    "initContainers": [c(n) for n in init],
                }
            }
        },
    }
    if replicas is not None:
        doc["spec"]["replicas"] = replicas
    return doc


def test_cpu_quantities_parse_to_cores():
    assert [quantity_cores(v) for v in ("100m", "2", "1.5", "250m", None)] == [
        0.1,
        2.0,
        1.5,
        0.25,
        0.0,
    ]


def test_cpu_is_counted_per_pod_times_replicas_as_memory_is():
    documents = [
        _cpu_workload("Deployment", "on-demand", 0, ["4"]),
        _cpu_workload("Deployment", "two", 2, ["500m", "250m"]),
        _cpu_workload("Deployment", "heavy-init", 1, ["1"], init=["3", "2"]),
        _cpu_workload("StatefulSet", "unstated", None, ["2"]),
        _cpu_workload("DaemonSet", "daemon", None, ["100m"]),
        {"kind": "Service", "metadata": {"name": "svc"}},
    ]

    assert scheduled_cores(documents) == 0 + 1.5 + 3 + 2 + 0.1
