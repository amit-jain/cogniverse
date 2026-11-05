"""The teacher lease's plan, mutex reading and once-per-session acquire.

The lease against the live cluster is tested in test_teacher_lease_cluster.py.
"""

from __future__ import annotations

import copy
import subprocess
import threading
import time
from pathlib import Path

import pytest
import yaml

from tests.utils import teacher_lease
from tests.utils.teacher_lease import (
    HOLD_DURATION,
    LEASE_LABEL,
    CliStep,
    MutexClaim,
    ScaleStep,
    TeacherLeaseError,
    TeacherRunPlan,
    holder_manifest,
    lease_teacher_for_session,
    mutex_claims,
    teacher_run_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / "charts" / "cogniverse"

SYNTHETIC_TEMPLATE = """
apiVersion: argoproj.io/v1alpha1
kind: WorkflowTemplate
metadata:
  name: lab-runner
  namespace: lab
spec:
  serviceAccountName: lab-sa
  volumes:
  - name: cfg
    configMap:
      name: lab-config
  templates:
  - name: teacher-run
    synchronization:
      mutex:
        name: teacher-slot
    steps:
    - - name: make-room
        templateRef:
          name: lab-runner
          template: make-room-for-teacher
  - name: make-room-for-teacher
    steps:
    - - name: record-pause
        template: pause
        arguments:
          parameters:
          - name: mode
            value: pause-serving
    - - name: stop-enc-a
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: enc-a}
          - {name: replicas, value: "0"}
      - name: stop-enc-b
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: enc-b}
          - {name: replicas, value: "0"}
    - - name: start-teacher
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: big-teacher}
          - {name: replicas, value: "2"}
  - name: restore-serving
    synchronization:
      mutex:
        name: teacher-slot
    steps:
    - - name: stop-teacher
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: big-teacher}
          - {name: replicas, value: "0"}
    - - name: start-enc-a
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: enc-a}
          - {name: replicas, value: "1"}
      - name: start-enc-b
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: enc-b}
          - {name: replicas, value: "3"}
    - - name: clear-pause
        template: pause
        arguments:
          parameters:
          - name: mode
            value: resume-serving
  - name: pause
    inputs:
      parameters:
      - name: mode
    container:
      image: lab/runtime:1
      command: [python, -m, lab_runtime.cli]
      args: [--mode, "{{inputs.parameters.mode}}", --run, "{{workflow.name}}",
             --services, "svc_a,svc_b"]
      env:
      - {name: BACKEND_URL, value: "http://lab-store"}
      - {name: BACKEND_PORT, value: "9000"}
      volumeMounts:
      - {name: cfg, mountPath: /app/configs/config.json, subPath: config.json}
  - name: scale
    inputs:
      parameters:
      - name: deployment
      - name: replicas
    container:
      image: lab/kubectl:1
      command: [kubectl]
      args: [scale, "deployment/{{inputs.parameters.deployment}}",
             "--replicas={{inputs.parameters.replicas}}", -n, lab]
"""


def _cli(mode: str) -> CliStep:
    return CliStep(
        module="lab_runtime.cli",
        args=(
            "--mode",
            mode,
            "--run",
            "{{workflow.name}}",
            "--services",
            "svc_a,svc_b",
        ),
        env=(("BACKEND_URL", "http://lab-store"), ("BACKEND_PORT", "9000")),
        config_map="lab-config",
        config_key="config.json",
    )


def _synthetic() -> dict:
    return yaml.safe_load(SYNTHETIC_TEMPLATE)


def _templates(template: dict) -> dict:
    return {t["name"]: t for t in template["spec"]["templates"]}


class TestTeacherRunPlan:
    def test_the_plan_is_the_templates_steps_in_order(self) -> None:
        plan = teacher_run_plan(_synthetic())

        assert plan == TeacherRunPlan(
            namespace="lab",
            mutex="teacher-slot",
            service_account="lab-sa",
            make_room=(
                (_cli("pause-serving"),),
                (ScaleStep("enc-a", 0), ScaleStep("enc-b", 0)),
                (ScaleStep("big-teacher", 2),),
            ),
            restore=(
                (ScaleStep("big-teacher", 0),),
                (ScaleStep("enc-a", 1), ScaleStep("enc-b", 3)),
                (_cli("resume-serving"),),
            ),
            volumes=({"name": "cfg", "configMap": {"name": "lab-config"}},),
        )
        assert plan.teacher == ScaleStep("big-teacher", 2)
        assert plan.paused == (ScaleStep("enc-a", 1), ScaleStep("enc-b", 3))
        assert plan.services == ("svc_a", "svc_b")

    def test_the_pause_step_renders_the_run_and_runs_this_interpreter(self) -> None:
        import sys

        plan = teacher_run_plan(_synthetic())

        assert plan.make_room[0][0].argv("teacher-lease-x7") == [
            sys.executable,
            "-m",
            "lab_runtime.cli",
            "--mode",
            "pause-serving",
            "--run",
            "teacher-lease-x7",
            "--services",
            "svc_a,svc_b",
        ]

    def test_an_unresolved_parameter_refuses_to_run(self) -> None:
        step = CliStep(
            module="lab_runtime.cli",
            args=("--tenant-id", "{{workflow.parameters.tenant-id}}"),
            env=(),
            config_map=None,
            config_key=None,
        )

        with pytest.raises(TeacherLeaseError) as caught:
            step.argv("run-1")

        assert str(caught.value) == (
            "lab_runtime.cli step keeps unresolved parameters "
            "['{{workflow.parameters.tenant-id}}']"
        )

    def test_a_restore_that_does_not_restart_a_stopped_service_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        restore = _templates(template)["restore-serving"]
        restore["steps"][1] = restore["steps"][1][:1]

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "make-room-for-teacher stops ['enc-a', 'enc-b'] but restore-serving "
            "starts ['enc-a']"
        )

    def test_a_restore_that_starts_services_before_stopping_the_teacher_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        restore = _templates(template)["restore-serving"]
        restore["steps"][0], restore["steps"][1] = (
            restore["steps"][1],
            restore["steps"][0],
        )

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "restore-serving must first stop the teacher big-teacher alone; its "
            "first group is [ScaleStep(deployment='enc-a', replicas=1), "
            "ScaleStep(deployment='enc-b', replicas=3)]"
        )

    def test_a_make_room_starting_two_deployments_is_refused(self) -> None:
        template = _synthetic()
        make_room = _templates(template)["make-room-for-teacher"]
        second = copy.deepcopy(make_room["steps"][2][0])
        second["name"] = "start-other"
        second["arguments"]["parameters"][0]["value"] = "other"
        make_room["steps"][2].append(second)

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "make-room-for-teacher starts ['big-teacher', 'other'], not one teacher"
        )

    def test_a_restore_under_another_mutex_is_refused(self) -> None:
        template = _synthetic()
        _templates(template)["restore-serving"]["synchronization"]["mutex"]["name"] = (
            "elsewhere"
        )

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "restore-serving holds mutex 'elsewhere' but the templates making "
            "room hold ['teacher-slot']"
        )

    def test_a_step_the_lease_cannot_execute_is_refused(self) -> None:
        template = _synthetic()
        _templates(template)["scale"]["container"]["command"] = ["sh", "-c"]

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "step 'stop-enc-a' runs ['sh', '-c', 'scale', 'deployment/enc-a', "
            "'--replicas=0', '-n', 'lab']; the lease executes only kubectl scale "
            "and python -m steps"
        )

    def test_a_scale_into_another_namespace_is_refused(self) -> None:
        template = _synthetic()
        _templates(template)["scale"]["container"]["args"][-1] = "prod"

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "step 'stop-enc-a' scales ['scale', 'deployment/enc-a', "
            "'--replicas=0', '-n', 'prod']; expected deployment/<name> "
            "--replicas=<n> -n lab"
        )

    def test_the_rendered_chart_plans_the_rocm_teacher_run(self) -> None:
        """The chart the e2e cluster deploys parses into the run it declares."""
        rendered = subprocess.run(
            [
                "helm",
                "template",
                "cogniverse",
                str(CHART),
                "--namespace",
                "cogniverse",
                "-f",
                str(CHART / "values.k3s.yaml"),
                "-f",
                str(CHART / "values.rocm.yaml"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rendered.returncode == 0, rendered.stderr
        (template,) = [
            d
            for d in yaml.safe_load_all(rendered.stdout)
            if d
            and d["kind"] == "WorkflowTemplate"
            and d["metadata"]["name"] == teacher_lease.RUNNER_TEMPLATE
        ]
        template["metadata"].setdefault("namespace", "cogniverse")

        plan = teacher_run_plan(template)

        assert (plan.namespace, plan.mutex, plan.service_account) == (
            "cogniverse",
            "optimization-teacher",
            "cogniverse",
        )
        assert plan.teacher == ScaleStep("cogniverse-vllm-llm-teacher", 1)
        assert plan.paused == (
            ScaleStep("cogniverse-vllm-colpali", 1),
            ScaleStep("cogniverse-vllm-omni-embed", 1),
            ScaleStep("cogniverse-vllm-asr", 1),
            ScaleStep("cogniverse-ingestor", 2),
        )
        assert plan.services == ("vllm_colpali", "vllm_omni_embed", "vllm_asr")
        pause = plan.make_room[0][0]
        assert (pause.module, pause.config_map, pause.config_key) == (
            "cogniverse_runtime.optimization_cli",
            "cogniverse-config",
            "config.json",
        )
        assert dict(pause.env)["BACKEND_URL"] == "http://cogniverse-vespa"
        assert dict(pause.env)["BACKEND_PORT"] == "8080"


def _workflow(name: str, phase: str, holding=(), waiting=()) -> dict:
    lock = {}
    if holding:
        lock["holding"] = [{"mutex": key, "holder": name} for key in holding]
    if waiting:
        lock["waiting"] = [{"mutex": key, "holder": "other"} for key in waiting]
    status = {"phase": phase}
    if lock:
        status["synchronization"] = {"mutex": lock}
    return {"metadata": {"name": name}, "status": status}


class TestMutexClaims:
    def test_holders_and_waiters_of_the_exact_lock_are_claims(self) -> None:
        workflows = [
            _workflow("opt-a", "Running", holding=["lab/Mutex/teacher-slot"]),
            _workflow("opt-b", "Pending", waiting=["lab/Mutex/teacher-slot"]),
            _workflow(
                "took-it",
                "Running",
                holding=["lab/Mutex/teacher-slot"],
                waiting=["lab/Mutex/teacher-slot"],
            ),
            _workflow("other-lock", "Running", holding=["lab/Mutex/optimize-t1"]),
            _workflow("other-ns", "Running", holding=["prod/Mutex/teacher-slot"]),
            _workflow("prefix", "Running", holding=["lab/Mutex/teacher-slot-2"]),
            _workflow("done", "Succeeded"),
            {"metadata": {"name": "new"}},
        ]

        assert mutex_claims(workflows, "lab", "teacher-slot") == [
            MutexClaim("opt-a", "Running", "holding"),
            MutexClaim("opt-b", "Pending", "waiting"),
            MutexClaim("took-it", "Running", "holding"),
        ]

    def test_the_holder_holds_the_plans_mutex_and_restores_on_exit(self) -> None:
        plan = teacher_run_plan(_synthetic())

        assert holder_manifest(plan, "lab-runner") == {
            "apiVersion": "argoproj.io/v1alpha1",
            "kind": "Workflow",
            "metadata": {
                "generateName": "teacher-lease-",
                "namespace": "lab",
                "labels": {LEASE_LABEL: "pytest"},
            },
            "spec": {
                "entrypoint": "hold",
                "onExit": "restore",
                "serviceAccountName": "lab-sa",
                "volumes": [{"name": "cfg", "configMap": {"name": "lab-config"}}],
                "templates": [
                    {
                        "name": "hold",
                        "synchronization": {"mutex": {"name": "teacher-slot"}},
                        "suspend": {"duration": HOLD_DURATION},
                    },
                    {
                        "name": "restore",
                        "steps": [
                            [
                                {
                                    "name": "restore-serving",
                                    "templateRef": {
                                        "name": "lab-runner",
                                        "template": "restore-serving",
                                    },
                                }
                            ]
                        ],
                    },
                ],
            },
        }


class _CountingLease:
    """A lease whose acquire lasts long enough for every racing caller to
    reach the session check while it runs."""

    def __init__(self, calls: list, failure: Exception | None = None):
        self.calls = calls
        self.failure = failure

    def acquire(self) -> bool:
        self.calls.append(threading.get_ident())
        time.sleep(0.3)
        if self.failure is not None:
            raise self.failure
        return True


@pytest.fixture
def fresh_session(monkeypatch):
    monkeypatch.setattr(teacher_lease, "_session", {})
    monkeypatch.setattr(teacher_lease, "_install_release_paths", lambda: None)
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)


def _race(count: int, factory) -> list:
    barrier = threading.Barrier(count)
    outcomes: list = [None] * count

    def call(index: int) -> None:
        barrier.wait()
        try:
            outcomes[index] = lease_teacher_for_session(factory)
        except Exception as exc:
            outcomes[index] = exc

    threads = [threading.Thread(target=call, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    return outcomes


class TestSessionLease:
    def test_concurrent_first_calls_acquire_once_and_share_the_lease(
        self, fresh_session
    ) -> None:
        calls: list = []
        built: list = []

        def factory():
            lease = _CountingLease(calls)
            built.append(lease)
            return lease

        outcomes = _race(8, factory)

        assert len(calls) == 1
        assert len(built) == 1
        assert outcomes == [built[0]] * 8

    def test_a_failed_acquire_is_raised_to_every_caller_without_retrying(
        self, fresh_session
    ) -> None:
        calls: list = []
        refusal = teacher_lease.TeacherLeaseRefused(
            "mutex 'optimization-teacher' is claimed by opt-a (holding, phase Running)"
        )

        outcomes = _race(4, lambda: _CountingLease(calls, refusal))
        with pytest.raises(teacher_lease.TeacherLeaseRefused) as again:
            lease_teacher_for_session(lambda: _CountingLease(calls))

        assert len(calls) == 1
        assert outcomes == [refusal] * 4
        assert again.value is refusal

    def test_a_teacher_named_in_inference_service_urls_is_not_leased(
        self, fresh_session, monkeypatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            '{"vllm_llm_teacher": "https://teacher.example/v1"}',
        )
        calls: list = []

        assert lease_teacher_for_session(lambda: calls.append(1)) is None
        assert calls == []
        assert teacher_lease._session == {}
