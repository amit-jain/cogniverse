"""The teacher-lease stand-in: the plan the lease parses from it mirrors the
chart's on-demand teacher run with stub deployments, and its stub teacher boots
and answers as a vLLM teacher does. No cluster: the chart is rendered with
helm, and the stub teacher runs on this host."""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import threading
import time

import pytest

from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.inference_health_check import probe_service_model
from tests.e2e.cluster import E2E_HOST_PORTS
from tests.utils.teacher_lease import (
    MAKE_ROOM,
    RUNNER_TEMPLATE,
    GoneStep,
    ScaleStep,
    TeacherLeaseError,
    teacher_completion,
    teacher_run_plan,
)
from tests.utils.teacher_lease_stand_in import (
    STAND_IN_LABEL,
    TEACHER_SERVER,
    free_node_port,
    render_on_demand_runner,
    stand_in_manifests,
)

TEACHER = get_inference_service_spec("vllm_llm_teacher")
RUN = "ab12cd"


@pytest.fixture(scope="module")
def rendered() -> list[dict]:
    return render_on_demand_runner("cogniverse")


def _runner(docs: list[dict]) -> dict:
    return next(
        d
        for d in docs
        if d["kind"] == "WorkflowTemplate" and d["metadata"]["name"] == RUNNER_TEMPLATE
    )


def _stub(deployment: str) -> str:
    return f"lease-{RUN}-{deployment.removeprefix('cogniverse-')}"


def _built(rendered: list[dict]) -> tuple[list[dict], str]:
    return stand_in_manifests(
        rendered,
        _runner(rendered),
        run_id=RUN,
        node_port=29011,
        teacher_model=TEACHER.model_id,
    )


def test_the_stand_in_plan_mirrors_the_on_demand_run_on_stub_deployments(rendered):
    real = teacher_run_plan(_runner(rendered))
    manifests, name = _built(rendered)
    template = next(m for m in manifests if m["kind"] == "WorkflowTemplate")

    plan = teacher_run_plan(template)

    assert name == f"lease-stand-in-{RUN}"
    assert plan.mutex == name
    assert plan.teacher == ScaleStep(_stub(real.teacher.deployment), 1)
    assert plan.paused == tuple(
        ScaleStep(_stub(s.deployment), s.replicas) for s in real.paused
    )
    assert plan.services == tuple(f"stand_in_{RUN}_{s}" for s in real.services)
    assert [len(group) for group in plan.make_room] == [
        len(group) for group in real.make_room
    ]
    assert [len(group) for group in plan.restore] == [
        len(group) for group in real.restore
    ]


def test_each_wait_selects_exactly_its_stub_deployments_pods(rendered):
    manifests, _ = _built(rendered)
    plan = teacher_run_plan(
        next(m for m in manifests if m["kind"] == "WorkflowTemplate")
    )
    deployments = {
        m["metadata"]["name"]: m for m in manifests if m["kind"] == "Deployment"
    }

    def selected(selector: str) -> list[str]:
        wanted = dict(pair.split("=", 1) for pair in selector.split(",")).items()
        return sorted(
            name
            for name, d in deployments.items()
            if wanted <= d["spec"]["template"]["metadata"]["labels"].items()
        )

    gone = [
        s
        for g in (*plan.make_room, *plan.restore)
        for s in g
        if isinstance(s, GoneStep)
    ]
    assert [selected(s.selector) for s in gone] == [
        [s.deployment] for s in plan.paused
    ] + [[plan.teacher.deployment]]
    service = next(m for m in manifests if m["kind"] == "Service")
    assert selected(
        ",".join(f"{k}={v}" for k, v in service["spec"]["selector"].items())
    ) == [plan.teacher.deployment]
    assert service["spec"]["ports"][0]["nodePort"] == 29011


def test_the_stubs_start_as_serving_leaves_them_and_carry_the_run_label(rendered):
    manifests, name = _built(rendered)
    plan = teacher_run_plan(
        next(m for m in manifests if m["kind"] == "WorkflowTemplate")
    )

    assert {
        m["metadata"]["name"]: m["spec"]["replicas"]
        for m in manifests
        if m["kind"] == "Deployment"
    } == {
        **{s.deployment: s.replicas for s in plan.paused},
        plan.teacher.deployment: 0,
    }
    assert {
        (m["kind"], m["metadata"]["labels"][STAND_IN_LABEL]) for m in manifests
    } == {
        ("ServiceAccount", RUN),
        ("Role", RUN),
        ("RoleBinding", RUN),
        ("WorkflowTemplate", RUN),
        ("Deployment", RUN),
        ("Service", RUN),
    }
    assert all(m["metadata"]["namespace"] == "cogniverse" for m in manifests), [
        m["metadata"]["name"] for m in manifests
    ]


def test_the_stand_in_runs_as_its_own_account_scaling_only_its_stubs(rendered):
    manifests, name = _built(rendered)
    by_kind = {m["kind"]: m for m in manifests if m["kind"] != "Deployment"}
    plan = teacher_run_plan(by_kind["WorkflowTemplate"])
    run_deployments = sorted(
        [plan.teacher.deployment, *(s.deployment for s in plan.paused)]
    )

    assert plan.service_account == name
    assert by_kind["ServiceAccount"]["metadata"]["name"] == name
    assert (
        by_kind["RoleBinding"]["roleRef"]["name"],
        by_kind["RoleBinding"]["subjects"],
    ) == (name, [{"kind": "ServiceAccount", "name": name, "namespace": "cogniverse"}])
    assert {
        (resource, tuple(sorted(rule["resourceNames"])))
        for rule in by_kind["Role"]["rules"]
        if "resourceNames" in rule
        for resource in rule["resources"]
    } == {
        ("deployments/scale", tuple(run_deployments)),
        ("deployments", tuple(run_deployments)),
    }


def test_a_render_without_a_teacher_run_is_refused(rendered):
    docs = copy.deepcopy(rendered)
    runner = _runner(docs)
    runner["spec"]["templates"] = [
        t for t in runner["spec"]["templates"] if t["name"] != MAKE_ROOM
    ]

    with pytest.raises(TeacherLeaseError) as refused:
        stand_in_manifests(
            docs, runner, run_id=RUN, node_port=29011, teacher_model=TEACHER.model_id
        )

    assert str(refused.value) == "the chart's on-demand render declares no teacher run"


def _service(*node_ports: int) -> dict:
    return {"spec": {"ports": [{"port": 80, "nodePort": port} for port in node_ports]}}


def test_the_teacher_takes_the_lowest_free_published_node_port():
    inference = sorted(node for node in E2E_HOST_PORTS.values() if 29000 < node < 30000)
    host = {node: host for host, node in E2E_HOST_PORTS.items()}

    assert free_node_port([_service(*inference[:3]), _service(inference[4])]) == (
        inference[3],
        host[inference[3]],
    )
    with pytest.raises(TeacherLeaseError) as refused:
        free_node_port([_service(*inference)])
    assert str(refused.value) == (
        "every inference node port in tests/e2e/cluster.py E2E_HOST_PORTS is "
        "taken; the stand-in teacher needs one"
    )


@pytest.fixture
def stub_teacher():
    """The stub teacher on a free host port, booting for 2 s."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-c", TEACHER_SERVER],
        env={
            **os.environ,
            "MODEL": TEACHER.model_id,
            "BOOT_SECONDS": "2",
            "PORT": str(port),
        },
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            assert time.monotonic() < deadline, "stub teacher did not listen"
            time.sleep(0.05)
    try:
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_the_stub_teacher_is_ready_at_once_but_reports_its_model_only_after_booting(
    stub_teacher,
):
    import httpx

    assert httpx.get(f"{stub_teacher}/ready").status_code == 200
    assert probe_service_model(stub_teacher) is None
    with pytest.raises(TeacherLeaseError) as booting:
        teacher_completion(stub_teacher, TEACHER.model_id)
    assert str(booting.value) == (
        f'teacher completion at {stub_teacher} returned 503: {{"error": "loading"}}'
    )

    time.sleep(2.2)

    assert probe_service_model(stub_teacher) == TEACHER.model_id
    answer = teacher_completion(stub_teacher, TEACHER.model_id)
    assert (
        answer["model"],
        len(answer["choices"]),
        answer["choices"][0]["finish_reason"],
        answer["usage"]["completion_tokens"],
    ) == (TEACHER.model_id, 1, "length", 1)


def test_the_stub_teacher_refuses_another_model(stub_teacher):
    time.sleep(2.2)

    with pytest.raises(TeacherLeaseError) as refused:
        teacher_completion(stub_teacher, "org/another-model")

    assert str(refused.value) == (
        f"teacher completion at {stub_teacher} returned 404: "
        '{"error": "model \'org/another-model\' does not exist"}'
    )


def test_the_stub_teacher_answers_concurrent_holders(stub_teacher):
    time.sleep(2.2)
    barrier = threading.Barrier(8)
    answers: list = [None] * 8

    def ask(index: int) -> None:
        barrier.wait()
        answers[index] = teacher_completion(stub_teacher, TEACHER.model_id)["model"]

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert answers == [TEACHER.model_id] * 8
