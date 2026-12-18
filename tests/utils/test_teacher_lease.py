"""The teacher lease's plan, mutex reading and once-per-session acquire.

The lease against the live cluster is tested in test_teacher_lease_cluster.py.
"""

from __future__ import annotations

import copy
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest
import yaml

from tests.utils import teacher_lease
from tests.utils.hermetic_llm import TEACHER_MODEL
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
from tests.utils.teacher_lease import (
    HOLD_DURATION,
    LEASE_LABEL,
    CliStep,
    GoneStep,
    MutexClaim,
    ReadyStep,
    ScaleStep,
    TeacherLeaseError,
    TeacherRunPlan,
    holder_manifest,
    lease_teacher_for_session,
    mutex_claims,
    runs_claiming_mutex,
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
    - - name: gone-enc-a
        template: gone
        arguments:
          parameters:
          - {name: selector, value: "app=enc-a"}
      - name: gone-enc-b
        template: gone
        arguments:
          parameters:
          - {name: selector, value: "app=enc-b"}
    - - name: start-teacher
        template: scale
        arguments:
          parameters:
          - {name: deployment, value: big-teacher}
          - {name: replicas, value: "2"}
    - - name: wait-teacher
        template: ready
        arguments:
          parameters:
          - {name: deployment, value: big-teacher}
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
    - - name: teacher-gone
        template: gone
        arguments:
          parameters:
          - {name: selector, value: "app=big-teacher"}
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
    - - name: wait-enc-a
        template: ready
        arguments:
          parameters:
          - {name: deployment, value: enc-a}
      - name: wait-enc-b
        template: ready
        arguments:
          parameters:
          - {name: deployment, value: enc-b}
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
  - name: ready
    inputs:
      parameters:
      - name: deployment
    container:
      image: lab/kubectl:1
      command: [kubectl]
      args: [rollout, status, "deployment/{{inputs.parameters.deployment}}",
             --timeout=30m, -n, lab]
  - name: gone
    inputs:
      parameters:
      - name: selector
    container:
      image: lab/kubectl:1
      command: [kubectl]
      args: [wait, --for=delete, pod, "--selector={{inputs.parameters.selector}}",
             --timeout=90s, -n, lab]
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


def _rendered_chart() -> list[dict]:
    """The chart as the e2e cluster deploys it."""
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
    documents = [d for d in yaml.safe_load_all(rendered.stdout) if d]
    for document in documents:
        document["metadata"].setdefault("namespace", "cogniverse")
    return documents


def _rendered(kind: str, name: str) -> dict:
    (document,) = [
        d
        for d in _rendered_chart()
        if d["kind"] == kind and d["metadata"]["name"] == name
    ]
    return document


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
                (GoneStep("app=enc-a", 90), GoneStep("app=enc-b", 90)),
                (ScaleStep("big-teacher", 2),),
                (ReadyStep("big-teacher", 1800),),
            ),
            restore=(
                (ScaleStep("big-teacher", 0),),
                (GoneStep("app=big-teacher", 90),),
                (ScaleStep("enc-a", 1), ScaleStep("enc-b", 3)),
                (ReadyStep("enc-a", 1800), ReadyStep("enc-b", 1800)),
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
        restore["steps"][2] = restore["steps"][2][:1]
        restore["steps"][3] = restore["steps"][3][:1]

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
        restore["steps"][0], restore["steps"][2] = (
            restore["steps"][2],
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
        second = copy.deepcopy(make_room["steps"][3][0])
        second["name"] = "start-other"
        second["arguments"]["parameters"][0]["value"] = "other"
        make_room["steps"][3].append(second)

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
            "'--replicas=0', '-n', 'lab']; the lease executes only kubectl scale, "
            "rollout status, wait --for=delete pod and python -m steps"
        )

    def test_a_teacher_started_before_the_stopped_pods_exit_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        make_room = _templates(template)["make-room-for-teacher"]
        make_room["steps"][2], make_room["steps"][3] = (
            make_room["steps"][3],
            make_room["steps"][2],
        )

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "make-room-for-teacher must wait for each of the 2 stopped "
            "deployments' pods to exit before starting the teacher; it waits "
            "for ['app=enc-a', 'app=enc-b'] before group 2"
        )

    def test_a_make_room_that_does_not_wait_for_the_teacher_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        _templates(template)["make-room-for-teacher"]["steps"].pop()

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "make-room-for-teacher must end by waiting for the teacher "
            "big-teacher to be ready; its last group is "
            "[ScaleStep(deployment='big-teacher', replicas=2)]"
        )

    def test_a_restore_that_clears_the_pause_before_serving_is_ready_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        restore = _templates(template)["restore-serving"]
        restore["steps"][3] = restore["steps"][3][:1]

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "restore-serving must wait for ['enc-a', 'enc-b'] to be ready before "
            "clearing the pause; it waits for ['enc-a']"
        )

    def test_a_restore_that_starts_serving_beside_a_stopping_teacher_is_refused(
        self,
    ) -> None:
        template = _synthetic()
        del _templates(template)["restore-serving"]["steps"][1]

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "restore-serving must wait for the teacher's pods to exit before "
            "starting serving; its second group is "
            "[ScaleStep(deployment='enc-a', replicas=1), "
            "ScaleStep(deployment='enc-b', replicas=3)]"
        )

    def test_a_wait_without_a_timeout_is_refused(self) -> None:
        template = _synthetic()
        _templates(template)["ready"]["container"]["args"][3] = "--watch"

        with pytest.raises(TeacherLeaseError) as caught:
            teacher_run_plan(template)

        assert str(caught.value) == (
            "step 'wait-teacher' waits without a --timeout=<n>[smh]: "
            "['rollout', 'status', 'deployment/big-teacher', '--watch', '-n', 'lab']"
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
        template = _rendered("WorkflowTemplate", teacher_lease.RUNNER_TEMPLATE)

        plan = teacher_run_plan(template)

        assert (plan.namespace, plan.mutex, plan.service_account) == (
            "cogniverse",
            "optimization-teacher",
            "cogniverse",
        )
        assert plan.teacher == ScaleStep("cogniverse-vllm-llm-teacher", 1)
        # The ingestor stops first, while the services it calls still serve.
        assert plan.paused == (
            ScaleStep("cogniverse-ingestor", 2),
            ScaleStep("cogniverse-vllm-llm-pro", 1),
            ScaleStep("cogniverse-vllm-omni-embed", 1),
            ScaleStep("cogniverse-vllm-asr", 1),
            ScaleStep("cogniverse-code-colbert-pylate", 1),
        )
        assert plan.services == (
            "vllm_llm_pro",
            "vllm_omni_embed",
            "vllm_asr",
            "code_colbert_pylate",
        )
        pause = plan.make_room[0][0]
        assert (pause.module, pause.config_map, pause.config_key) == (
            "cogniverse_runtime.optimization_cli",
            "cogniverse-config",
            "config.json",
        )
        assert dict(pause.env)["BACKEND_URL"] == "http://cogniverse-vespa"
        assert dict(pause.env)["BACKEND_PORT"] == "8080"
        assert plan.make_room[2] == (
            GoneStep(
                "app.kubernetes.io/instance=cogniverse,"
                "app.kubernetes.io/component=ingestor",
                1800,
            ),
        )
        assert plan.make_room[4] == tuple(
            GoneStep(f"app.kubernetes.io/instance=cogniverse,{component}", 1800)
            for component in (
                "app.kubernetes.io/component=inference-vllm_llm_pro",
                "app.kubernetes.io/component=inference-vllm_omni_embed",
                "app.kubernetes.io/component=inference-vllm_asr",
                "app.kubernetes.io/component=inference-code_colbert_pylate",
            )
        )
        assert plan.make_room[-1] == (ReadyStep("cogniverse-vllm-llm-teacher", 1800),)
        assert plan.restore[1] == (
            GoneStep(
                "app.kubernetes.io/instance=cogniverse,"
                "app.kubernetes.io/component=inference-vllm_llm_teacher",
                1800,
            ),
        )
        # The services are ready before the ingestor that calls them starts.
        assert plan.restore[3] == tuple(
            ReadyStep(step.deployment, 1800) for step in plan.paused[1:]
        )
        assert plan.restore[5] == (ReadyStep("cogniverse-ingestor", 1800),)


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


def _run(name: str, spec: dict, phase: str | None = "Running") -> dict:
    workflow = {"metadata": {"name": name}, "spec": spec}
    if phase is not None:
        workflow["status"] = {"phase": phase}
    return workflow


class TestRunsClaimingMutex:
    def test_every_unfinished_run_of_the_chart_that_claims_the_teacher_is_listed(
        self,
    ) -> None:
        """A run whose claim is in its exit handler or one templateRef away
        claims as surely as one holding now."""
        documents = _rendered_chart()
        templates = [d for d in documents if d["kind"] == "WorkflowTemplate"]
        crons = {
            d["metadata"]["name"]: d["spec"]["workflowSpec"]
            for d in documents
            if d["kind"] == "CronWorkflow"
        }
        runner = {"workflowTemplateRef": {"name": teacher_lease.RUNNER_TEMPLATE}}
        jobs = {"workflowTemplateRef": {"name": "cogniverse-job-runner"}}
        (runner_template,) = [
            t
            for t in templates
            if t["metadata"]["name"] == teacher_lease.RUNNER_TEMPLATE
        ]
        plan = teacher_run_plan(runner_template)
        workflows = [
            _run("triggered-between-claims", runner),
            _run("triggered-done", runner, "Succeeded"),
            _run("triggered-failed", runner, "Failed"),
            _run("reaper", crons["cogniverse-serving-pause-reaper"]),
            _run("agent-optimization", crons["cogniverse-agent-optimization"]),
            _run("router-adapter", crons["cogniverse-router-adapter"], "Pending"),
            _run("lease-just-created", holder_manifest(plan)["spec"], None),
            _run("distillation", crons["cogniverse-scheduled-distillation"]),
            _run("synthetic", crons["cogniverse-synthetic-generation"]),
            _run("job", jobs),
        ]

        assert runs_claiming_mutex(workflows, templates, plan.mutex) == [
            "triggered-between-claims",
            "reaper",
            "agent-optimization",
            "router-adapter",
            "lease-just-created",
        ]
        assert runs_claiming_mutex(workflows, templates, "another-mutex") == []

    def test_steps_and_dag_tasks_are_followed_and_a_cycle_ends(self) -> None:
        runner = _synthetic()
        looping = {
            "entrypoint": "a",
            "templates": [
                {"name": "a", "steps": [[{"name": "to-b", "template": "b"}]]},
                {"name": "b", "steps": [[{"name": "to-a", "template": "a"}]]},
            ],
        }
        dag = {
            "entrypoint": "main",
            "templates": [
                {
                    "name": "main",
                    "dag": {
                        "tasks": [
                            {
                                "name": "teach",
                                "templateRef": {
                                    "name": "lab-runner",
                                    "template": "teacher-run",
                                },
                            }
                        ]
                    },
                }
            ],
        }

        assert runs_claiming_mutex(
            [_run("looping", looping), _run("dag", dag)], [runner], "teacher-slot"
        ) == ["dag"]

    def test_a_run_built_from_a_template_the_cluster_lacks_is_refused(
        self,
    ) -> None:
        gone = {"workflowTemplateRef": {"name": "lab-gone"}}
        missing_step = {
            "templates": [
                {
                    "name": "main",
                    "steps": [
                        [
                            {
                                "name": "x",
                                "templateRef": {
                                    "name": "lab-runner",
                                    "template": "no-such-step",
                                },
                            }
                        ]
                    ],
                }
            ]
        }

        with pytest.raises(
            TeacherLeaseError,
            match=r"^Workflow orphan references WorkflowTemplate 'lab-gone', "
            r"which the cluster does not have$",
        ):
            runs_claiming_mutex([_run("orphan", gone)], [_synthetic()], "teacher-slot")
        with pytest.raises(
            TeacherLeaseError, match=r"^lab-runner has no template 'no-such-step'$"
        ):
            runs_claiming_mutex(
                [_run("typo", missing_step)], [_synthetic()], "teacher-slot"
            )


class _RecordingKubectl(teacher_lease.Kubectl):
    """kubectl whose calls are recorded; ``failing`` raises like a step that
    ran out its timeout."""

    def __init__(self, failing: tuple[str, ...]):
        super().__init__(context="lab", namespace="lab")
        self.calls: list[tuple[str, ...]] = []
        self.failing = failing

    def run(self, *args, stdin=None, timeout=60.0) -> str:
        self.calls.append(args)
        if args == self.failing:
            raise TeacherLeaseError(f"{' '.join(args)} timed out")
        return ""


class TestRestore:
    def test_a_teacher_that_does_not_exit_leaves_serving_stopped(
        self, tmp_path
    ) -> None:
        stuck = ("wait", "--for=delete", "pod", "--selector=app=big-teacher")
        kubectl = _RecordingKubectl(failing=(*stuck, "--timeout=90s"))
        lease = teacher_lease.TeacherLease(
            kubectl=kubectl, state_dir=tmp_path, teacher_url="http://teacher.lab"
        )
        lease.plan = teacher_run_plan(_synthetic())

        with pytest.raises(TeacherLeaseError) as caught:
            lease._restore(lease.plan, "holder-1")

        assert str(caught.value) == (
            "wait --for=delete pod --selector=app=big-teacher --timeout=90s timed out"
        )
        assert kubectl.calls == [
            ("scale", "deployment/big-teacher", "--replicas=0"),
            (*stuck, "--timeout=90s"),
        ]

    def test_restore_waits_for_each_service_before_clearing_the_pause(
        self, tmp_path, monkeypatch
    ) -> None:
        kubectl = _RecordingKubectl(failing=())
        lease = teacher_lease.TeacherLease(
            kubectl=kubectl, state_dir=tmp_path, teacher_url="http://teacher.lab"
        )
        lease.plan = teacher_run_plan(_synthetic())
        cleared: list[str] = []
        monkeypatch.setattr(
            lease, "_run_cli", lambda step, run: cleared.append(step.option("--mode"))
        )
        monkeypatch.setattr(lease, "_end_holder", lambda workflow: None)

        lease._restore(lease.plan, "holder-1")

        assert kubectl.calls == [
            ("scale", "deployment/big-teacher", "--replicas=0"),
            (
                "wait",
                "--for=delete",
                "pod",
                "--selector=app=big-teacher",
                "--timeout=90s",
            ),
            ("scale", "deployment/enc-a", "--replicas=1"),
            ("scale", "deployment/enc-b", "--replicas=3"),
            ("rollout", "status", "deployment/enc-a", "--timeout=1800s"),
            ("rollout", "status", "deployment/enc-b", "--timeout=1800s"),
        ]
        assert cleared == ["resume-serving"]


class _TemplateKubectl(teacher_lease.Kubectl):
    """kubectl that answers every read with one WorkflowTemplate."""

    def __init__(self, template: dict):
        super().__init__(context="lab", namespace="lab")
        self.template = template
        self.calls: list[tuple[str, ...]] = []

    def run(self, *args, stdin=None, timeout=60.0) -> str:
        self.calls.append(args)
        return json.dumps(self.template)


def _always_up(template: dict) -> dict:
    """The template as a chart whose teacher is always up renders it."""
    template = copy.deepcopy(template)
    template["spec"]["templates"] = [
        t for t in template["spec"]["templates"] if t["name"] != teacher_lease.MAKE_ROOM
    ]
    return template


class TestTeacherThatIsAlwaysUp:
    READ = ("get", "workflowtemplate", "cogniverse-optimization-runner", "-o", "json")

    def _lease(self, tmp_path, teacher_url: str, **options):
        kubectl = _TemplateKubectl(_always_up(_synthetic()))
        lease = teacher_lease.TeacherLease(
            kubectl=kubectl, state_dir=tmp_path, teacher_url=teacher_url, **options
        )
        return kubectl, lease

    def test_the_synthetic_template_stops_declaring_a_teacher_run(self) -> None:
        assert teacher_lease.declares_teacher_run(_synthetic()) is True
        assert teacher_lease.declares_teacher_run(_always_up(_synthetic())) is False

    def test_a_teacher_that_answers_is_used_without_scaling_anything(
        self, tmp_path
    ) -> None:
        teacher = serve_llm_endpoint(model=TEACHER_MODEL)
        try:
            kubectl, lease = self._lease(tmp_path, teacher.api_base.removesuffix("/v1"))

            leased = lease.acquire()
            lease.release()
        finally:
            teacher.close()

        assert leased is False
        assert kubectl.calls == [self.READ]
        assert (lease.workflow, lease.plan) == (None, None)
        assert json.loads((tmp_path / "lease.json").read_text()) == {
            "workflow": "",
            "holders": [],
        }
        assert [path for path, _ in teacher.received] == [
            "/health",
            "/v1/models",
            "/v1/chat/completions",
        ]

    def test_a_teacher_that_does_not_answer_fails_the_acquire(self, tmp_path) -> None:
        kubectl, lease = self._lease(
            tmp_path, "http://127.0.0.1:9", boot_deadline_seconds=0
        )

        with pytest.raises(TeacherLeaseError) as caught:
            lease.acquire()

        assert str(caught.value) == (
            "teacher at http://127.0.0.1:9 reported no model within its 0s "
            "boot deadline"
        )
        assert kubectl.calls == [self.READ]

    def test_a_teacher_serving_another_model_fails_the_acquire(self, tmp_path) -> None:
        teacher = serve_llm_endpoint(model="lab/another-model")
        try:
            _, lease = self._lease(tmp_path, teacher.api_base.removesuffix("/v1"))

            with pytest.raises(RuntimeError) as caught:
                lease.acquire()
        finally:
            teacher.close()

        assert str(caught.value) == (
            f"LLM teacher endpoint {teacher.api_base} serves 'lab/another-model' "
            f"but the configured teacher model is 'openai/{TEACHER_MODEL}'; "
            "requests for an unserved model id are rejected"
        )

    def test_sessions_acquiring_at_once_each_use_the_teacher(self, tmp_path) -> None:
        teacher = serve_llm_endpoint(model=TEACHER_MODEL)
        barrier = threading.Barrier(4)
        outcomes: list = []

        def acquire() -> None:
            kubectl, lease = self._lease(tmp_path, teacher.api_base.removesuffix("/v1"))
            barrier.wait()
            outcomes.append((lease.acquire(), kubectl.calls))

        try:
            threads = [threading.Thread(target=acquire) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            teacher.close()

        assert outcomes == [(False, [self.READ])] * 4
        assert json.loads((tmp_path / "lease.json").read_text()) == {
            "workflow": "",
            "holders": [],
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
