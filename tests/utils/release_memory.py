"""Memory and CPU a rendered release asks the scheduler for."""

from __future__ import annotations

RESIDENT_KINDS = frozenset({"Deployment", "StatefulSet", "DaemonSet"})


def quantity_gib(value: str | None) -> float:
    """Parse a Kubernetes memory quantity into GiB."""
    if value is None:
        return 0.0
    text = str(value)
    for suffix, scale in (
        ("Gi", 1.0),
        ("Mi", 1 / 1024),
        ("Ki", 1 / 1024**2),
        ("G", 1e9 / 1024**3),
        ("M", 1e6 / 1024**3),
    ):
        if text.endswith(suffix):
            return float(text[: -len(suffix)]) * scale
    return float(text) / 1024**3


def quantity_cores(value: str | None) -> float:
    """Parse a Kubernetes CPU quantity into cores."""
    if value is None:
        return 0.0
    text = str(value)
    if text.endswith("m"):
        return float(text[:-1]) / 1000
    return float(text)


def _requested(container: dict, resource: str, parse) -> float:
    return parse(
        ((container.get("resources") or {}).get("requests") or {}).get(resource)
    )


def _workload_requests(documents: list[dict], resource: str, parse) -> dict:
    requests: dict[str, float] = {}
    for document in documents:
        if not document or document.get("kind") not in RESIDENT_KINDS:
            continue
        spec = document["spec"]["template"]["spec"]
        replicas = (
            1
            if document["kind"] == "DaemonSet"
            else document["spec"].get("replicas", 1)
        )
        running = sum(
            _requested(c, resource, parse) for c in spec.get("containers", [])
        )
        init = max(
            [_requested(c, resource, parse) for c in spec.get("initContainers", [])]
            or [0.0]
        )
        requests[document["metadata"]["name"]] = max(running, init) * replicas
    return requests


def workload_requests_gib(documents: list[dict]) -> dict[str, float]:
    """What each resident workload reserves: per pod ``max(largest init
    container, sum of the run containers)`` - init containers finish before
    the others start - times its replicas. An on-demand deployment
    (replicas 0) reserves nothing while idle."""
    return _workload_requests(documents, "memory", quantity_gib)


def scheduled_memory_gib(documents: list[dict]) -> float:
    """Memory the scheduler must find for one copy of the release."""
    return sum(workload_requests_gib(documents).values())


def scheduled_cores(documents: list[dict]) -> float:
    """CPU the scheduler must find for one copy of the release, counted as
    ``workload_requests_gib`` counts memory."""
    return sum(_workload_requests(documents, "cpu", quantity_cores).values())
