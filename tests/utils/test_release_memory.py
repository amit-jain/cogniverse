"""What a rendered release asks the scheduler for, on synthetic manifests."""

from tests.utils.release_memory import scheduled_memory_gib, workload_requests_gib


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
