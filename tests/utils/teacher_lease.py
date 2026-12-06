"""Bring the e2e cluster's on-demand teacher up for a test session.

A cluster that runs ``vllm_llm_teacher`` at replicas 0 has an optimization run
make room for it by stopping the services its GPU share comes out of, and
restore them when it ends. A session whose tests call the teacher does the
same through a :class:`TeacherLease`, executing the steps the DEPLOYED
``cogniverse-optimization-runner`` WorkflowTemplate declares in
``make-room-for-teacher`` and ``restore-serving``. A cluster that keeps the
teacher up declares no such steps, and the lease only checks it answers.

The lease holds the template's teacher mutex for its whole life through a
holder Workflow whose ``hold`` node is a mutex-guarded suspend, so a real run
queues behind the session instead of tearing the teacher down under it. The
holder's exit handler is the template's own ``restore-serving``: a session
that dies without releasing loses the hold after ``HOLD_DURATION`` and Argo
restores serving.

Sessions on this host share one lease: holders are recorded in a lock-guarded
file, and the last live holder restores.
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlparse

import httpx

from tests.e2e.cluster import E2E_HOST_PORTS, KUBECTL_CONTEXT

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMESPACE = "cogniverse"
RUNNER_TEMPLATE = "cogniverse-optimization-runner"
MAKE_ROOM = "make-room-for-teacher"
RESTORE = "restore-serving"
LEASE_LABEL = "cogniverse.io/teacher-lease"
LEASE_STATE_DIR = REPO_ROOT / "outputs" / ".hermetic" / "teacher-lease"
HOLD_DURATION = "8h"
DONE_PHASES = frozenset({"Succeeded", "Failed", "Error"})
_KUBECTL_TIMEOUT_S = 60.0
_CLI_TIMEOUT_S = 180.0
_HOLDER_CLAIM_TIMEOUT_S = 60.0
_HOLDER_EXIT_TIMEOUT_S = 600.0
# Pods past their termination grace still need the kubelet to report them gone.
_POLL_INTERVAL_S = 5.0
_COMPLETION_TIMEOUT_S = 120.0
_PLACEHOLDER = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


class TeacherLeaseError(RuntimeError):
    """The lease could not bring the teacher up or restore serving."""


class TeacherLeaseRefused(TeacherLeaseError):
    """A Workflow holds or waits on the teacher mutex; a real run owns it."""


@dataclass(frozen=True)
class ScaleStep:
    deployment: str
    replicas: int


@dataclass(frozen=True)
class CliStep:
    """A step running a Python module of the runtime image."""

    module: str
    args: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    config_map: str | None
    config_key: str | None

    def argv(self, run: str) -> list[str]:
        rendered = [arg.replace("{{workflow.name}}", run) for arg in self.args]
        unresolved = [arg for arg in rendered if _PLACEHOLDER.search(arg)]
        if unresolved:
            raise TeacherLeaseError(
                f"{self.module} step keeps unresolved parameters {unresolved}"
            )
        return [sys.executable, "-m", self.module, *rendered]

    def option(self, name: str) -> str:
        args = list(self.args)
        if name not in args or args.index(name) + 1 >= len(args):
            raise TeacherLeaseError(f"{self.module} step passes no {name}: {args}")
        return args[args.index(name) + 1]


@dataclass(frozen=True)
class ReadyStep:
    """``kubectl rollout status``: the deployment's pods report ready."""

    deployment: str
    timeout_s: float


@dataclass(frozen=True)
class GoneStep:
    """``kubectl wait --for=delete pod``: the selected pods have exited."""

    selector: str
    timeout_s: float


Step = ScaleStep | CliStep | ReadyStep | GoneStep


def _scales(groups) -> list[ScaleStep]:
    return [s for g in groups for s in g if isinstance(s, ScaleStep)]


def _of(kind, groups) -> list:
    return [s for g in groups for s in g if isinstance(s, kind)]


def _clis(groups) -> list[CliStep]:
    return [s for g in groups for s in g if isinstance(s, CliStep)]


@dataclass(frozen=True)
class TeacherRunPlan:
    """The teacher run's steps as the deployed WorkflowTemplate declares them."""

    namespace: str
    mutex: str
    service_account: str
    make_room: tuple[tuple[Step, ...], ...]
    restore: tuple[tuple[Step, ...], ...]
    # The template's volumes, which a Workflow calling its steps by
    # templateRef must declare itself.
    volumes: tuple[dict, ...] = ()

    @property
    def teacher(self) -> ScaleStep:
        return next(s for s in _scales(self.make_room) if s.replicas > 0)

    @property
    def paused(self) -> tuple[ScaleStep, ...]:
        """The deployments make-room stops, at the counts restore gives back."""
        restored = {s.deployment: s for s in _scales(self.restore) if s.replicas > 0}
        return tuple(
            restored[s.deployment] for s in _scales(self.make_room) if s.replicas == 0
        )

    @property
    def services(self) -> tuple[str, ...]:
        return tuple(_clis(self.make_room)[0].option("--services").split(","))


def _substitute(text: str, parameters: dict[str, str]) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        if not name.startswith("inputs.parameters."):
            return match.group(0)
        key = name[len("inputs.parameters.") :]
        if key not in parameters:
            raise TeacherLeaseError(f"step passes no parameter {key!r}")
        return parameters[key]

    return _PLACEHOLDER.sub(replace, text)


def _step(templates: dict[str, dict], volumes: list, step: dict, ns: str) -> Step:
    target = templates.get(step.get("template", ""))
    if target is None or "container" not in target:
        raise TeacherLeaseError(
            f"step {step.get('name')!r} runs {step.get('template')!r}, which is "
            "not a container template of this WorkflowTemplate"
        )
    parameters = {
        p["name"]: str(p["value"])
        for p in step.get("arguments", {}).get("parameters", [])
    }
    for declared in target.get("inputs", {}).get("parameters", []):
        if declared["name"] not in parameters and "value" in declared:
            parameters[declared["name"]] = str(declared["value"])
    container = target["container"]
    command = [_substitute(c, parameters) for c in container.get("command", [])]
    args = [_substitute(a, parameters) for a in container.get("args", [])]
    if command == ["kubectl"] and args[:1] == ["scale"]:
        return _scale_step(step, args, ns)
    if command == ["kubectl"] and args[:2] == ["rollout", "status"]:
        return ReadyStep(
            deployment=_flagged(step, args, ns, "deployment/"),
            timeout_s=_timeout_s(step, args),
        )
    if command == ["kubectl"] and args[:3] == ["wait", "--for=delete", "pod"]:
        return GoneStep(
            selector=_flagged(step, args, ns, "--selector="),
            timeout_s=_timeout_s(step, args),
        )
    if len(command) == 3 and command[:2] == ["python", "-m"]:
        return _cli_step(volumes, container, command[2], args)
    raise TeacherLeaseError(
        f"step {step.get('name')!r} runs {command + args}; the lease executes "
        "only kubectl scale, rollout status, wait --for=delete pod and "
        "python -m steps"
    )


_DURATION = re.compile(r"^(\d+)([smh])$")


def _timeout_s(step: dict, args: list[str]) -> float:
    raw = next((a[len("--timeout=") :] for a in args if a.startswith("--timeout=")), "")
    match = _DURATION.match(raw)
    if match is None:
        raise TeacherLeaseError(
            f"step {step.get('name')!r} waits without a --timeout=<n>[smh]: {args}"
        )
    return int(match.group(1)) * {"s": 1, "m": 60, "h": 3600}[match.group(2)]


def _flagged(step: dict, args: list[str], ns: str, prefix: str) -> str:
    value = next((a[len(prefix) :] for a in args if a.startswith(prefix)), None)
    target_ns = args[args.index("-n") + 1] if "-n" in args[:-1] else None
    if not value or target_ns != ns:
        raise TeacherLeaseError(
            f"step {step.get('name')!r} runs {args}; expected {prefix}<value> -n {ns}"
        )
    return value


def _scale_step(step: dict, args: list[str], ns: str) -> ScaleStep:
    deployment = next((a for a in args if a.startswith("deployment/")), None)
    replicas = next((a for a in args if a.startswith("--replicas=")), None)
    target_ns = args[args.index("-n") + 1] if "-n" in args[:-1] else None
    if deployment is None or replicas is None or target_ns != ns:
        raise TeacherLeaseError(
            f"step {step.get('name')!r} scales {args}; expected "
            f"deployment/<name> --replicas=<n> -n {ns}"
        )
    return ScaleStep(
        deployment=deployment[len("deployment/") :],
        replicas=int(replicas[len("--replicas=") :]),
    )


def _cli_step(volumes: list, container: dict, module: str, args: list[str]) -> CliStep:
    config_map = config_key = None
    for mount in container.get("volumeMounts", []):
        if mount.get("mountPath", "").endswith("configs/config.json"):
            by_name = {v["name"]: v for v in volumes}
            config_map = by_name.get(mount["name"], {}).get("configMap", {}).get("name")
            config_key = mount.get("subPath")
    return CliStep(
        module=module,
        args=tuple(args),
        env=tuple(
            (e["name"], str(e["value"]))
            for e in container.get("env", [])
            if "value" in e
        ),
        config_map=config_map,
        config_key=config_key,
    )


def _steps_of(templates: dict[str, dict], volumes: list, name: str, ns: str):
    template = templates.get(name)
    if template is None or "steps" not in template:
        raise TeacherLeaseError(f"WorkflowTemplate has no steps template {name!r}")
    return tuple(
        tuple(_step(templates, volumes, step, ns) for step in group)
        for group in template["steps"]
    )


def _mutex_of(template: dict) -> str | None:
    return (template.get("synchronization") or {}).get("mutex", {}).get("name")


def declares_teacher_run(template: dict) -> bool:
    """Whether the template makes room for a teacher. A chart whose teacher is
    always up renders none."""
    return any(t["name"] == MAKE_ROOM for t in template["spec"]["templates"])


def teacher_run_plan(template: dict) -> TeacherRunPlan:
    """Parse the teacher run out of a WorkflowTemplate, refusing any shape the
    lease cannot execute and restore exactly."""
    spec = template["spec"]
    ns = template["metadata"]["namespace"]
    volumes = spec.get("volumes", [])
    templates = {t["name"]: t for t in spec["templates"]}
    plan = TeacherRunPlan(
        namespace=ns,
        mutex=_mutex_of(templates.get(RESTORE, {})) or "",
        service_account=spec.get("serviceAccountName", ""),
        make_room=_steps_of(templates, volumes, MAKE_ROOM, ns),
        restore=_steps_of(templates, volumes, RESTORE, ns),
        volumes=tuple(volumes),
    )
    callers = {
        _mutex_of(t)
        for t in spec["templates"]
        for group in t.get("steps", [])
        for step in group
        if MAKE_ROOM
        in (step.get("template"), (step.get("templateRef") or {}).get("template"))
    }
    problems = []
    if not plan.mutex or callers != {plan.mutex}:
        problems.append(
            f"{RESTORE} holds mutex {plan.mutex!r} but the templates making room "
            f"hold {sorted(map(str, callers))}"
        )
    started = [s.deployment for s in _scales(plan.make_room) if s.replicas > 0]
    stopped = {s.deployment for s in _scales(plan.make_room) if s.replicas == 0}
    restarted = {s.deployment for s in _scales(plan.restore) if s.replicas > 0}
    restore_stops = [s.deployment for s in _scales(plan.restore) if s.replicas == 0]
    if len(started) != 1:
        problems.append(f"{MAKE_ROOM} starts {started}, not one teacher")
    elif restore_stops != started or plan.restore[0] != (ScaleStep(started[0], 0),):
        problems.append(
            f"{RESTORE} must first stop the teacher {started[0]} alone; its "
            f"first group is {list(plan.restore[0])}"
        )
    if not stopped or stopped != restarted:
        problems.append(
            f"{MAKE_ROOM} stops {sorted(stopped)} but {RESTORE} starts "
            f"{sorted(restarted)}"
        )
    modes = [
        [s.option("--mode") for s in _clis(plan.make_room)],
        [s.option("--mode") for s in _clis(plan.restore)],
    ]
    if modes != [["pause-serving"], ["resume-serving"]]:
        problems.append(f"serving-pause modes are {modes}")
    gone = _of(GoneStep, plan.make_room)
    start_at = next(
        (
            i
            for i, group in enumerate(plan.make_room)
            if any(isinstance(x, ScaleStep) and x.replicas > 0 for x in group)
        ),
        len(plan.make_room),
    )
    if len(gone) != len(stopped) or _of(GoneStep, plan.make_room[start_at:]):
        problems.append(
            f"{MAKE_ROOM} must wait for each of the {len(stopped)} stopped "
            "deployments' pods to exit before starting the teacher; it waits "
            f"for {[x.selector for x in gone]} before group {start_at}"
        )
    last = list(plan.make_room[-1]) if plan.make_room else []
    if started and not (
        len(last) == 1
        and isinstance(last[0], ReadyStep)
        and last[0].deployment == started[0]
    ):
        problems.append(
            f"{MAKE_ROOM} must end by waiting for the teacher {started[0]} to be "
            f"ready; its last group is {last}"
        )
    if len(plan.restore) < 2 or not (
        len(plan.restore[1]) == 1 and isinstance(plan.restore[1][0], GoneStep)
    ):
        problems.append(
            f"{RESTORE} must wait for the teacher's pods to exit before starting "
            f"serving; its second group is "
            f"{list(plan.restore[1]) if len(plan.restore) > 1 else []}"
        )
    clear_at = next(
        i for i, g in enumerate(plan.restore) if any(isinstance(s, CliStep) for s in g)
    )
    ready_before_clear = {s.deployment for s in _of(ReadyStep, plan.restore[:clear_at])}
    if ready_before_clear != restarted:
        problems.append(
            f"{RESTORE} must wait for {sorted(restarted)} to be ready before "
            f"clearing the pause; it waits for {sorted(ready_before_clear)}"
        )
    if problems:
        raise TeacherLeaseError("; ".join(problems))
    return plan


@dataclass(frozen=True)
class MutexClaim:
    workflow: str
    phase: str
    state: str


def mutex_claims(
    workflows: Sequence[dict], namespace: str, mutex: str
) -> list[MutexClaim]:
    """Every Workflow holding or waiting on ``mutex``, by its exact lock key.

    Argo keeps a workflow's ``waiting`` entry after it takes the lock, so a
    workflow listed as holding is holding, whatever else it lists.
    """
    key = f"{namespace}/Mutex/{mutex}"
    claims = []
    for workflow in workflows:
        status = workflow.get("status") or {}
        lock = (status.get("synchronization") or {}).get("mutex") or {}
        for state in ("holding", "waiting"):
            if any(entry.get("mutex") == key for entry in lock.get(state) or []):
                claims.append(
                    MutexClaim(
                        workflow=workflow["metadata"]["name"],
                        phase=status.get("phase", ""),
                        state=state,
                    )
                )
                break
    return claims


def runs_claiming_mutex(
    workflows: Sequence[dict], workflow_templates: Sequence[dict], mutex: str
) -> list[str]:
    """Every unfinished Workflow with a template that claims ``mutex``: its
    own, one of the WorkflowTemplate it is built from, or one any step
    references, however deep. A run between two claims (its body's and its
    exit handler's) holds and waits on nothing, yet claims again."""
    catalog = {
        t["metadata"]["name"]: {x["name"]: x for x in t["spec"]["templates"]}
        for t in workflow_templates
    }

    def templates_of(name: str, by: str) -> dict[str, dict]:
        if name not in catalog:
            raise TeacherLeaseError(
                f"{by} references WorkflowTemplate {name!r}, which the cluster "
                "does not have"
            )
        return catalog[name]

    def claims(owner: str, templates: dict, name: str, seen: set) -> bool:
        if (owner, name) in seen:
            return False
        seen.add((owner, name))
        if name not in templates:
            raise TeacherLeaseError(f"{owner} has no template {name!r}")
        template = templates[name]
        if _mutex_of(template) == mutex:
            return True
        steps = [step for group in template.get("steps") or [] for step in group]
        for step in steps + ((template.get("dag") or {}).get("tasks") or []):
            ref = step.get("templateRef")
            if ref is None:
                found = claims(owner, templates, step["template"], seen)
            else:
                found = claims(
                    ref["name"],
                    templates_of(ref["name"], owner),
                    ref["template"],
                    seen,
                )
            if found:
                return True
        return False

    runs = []
    for workflow in workflows:
        if (workflow.get("status") or {}).get("phase") in DONE_PHASES:
            continue
        name = workflow["metadata"]["name"]
        owner = f"Workflow {name}"
        spec = workflow.get("spec") or {}
        built_from = spec.get("workflowTemplateRef")
        templates = {
            **(templates_of(built_from["name"], owner) if built_from else {}),
            **{t["name"]: t for t in spec.get("templates") or []},
        }
        seen: set = set()
        if any(claims(owner, templates, t, seen) for t in templates):
            runs.append(name)
    return runs


def end_workflow(
    kubectl: "Kubectl",
    name: str,
    strategy: str,
    *,
    timeout_s: float,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Shut a Workflow down (``Stop`` runs its exit handler, ``Terminate``
    does not), wait for it to finish, and delete it; returns its final status.

    A finished Workflow has released its locks. Deleting one that still holds
    a mutex leaves the controller releasing it late, with the next claimant
    queued behind a Workflow that no longer exists.
    """
    kubectl.run(
        "patch",
        "workflow",
        name,
        "--type=merge",
        "-p",
        json.dumps({"spec": {"shutdown": strategy}}),
    )
    deadline = now() + timeout_s
    while True:
        status = kubectl.json("get", "workflow", name).get("status") or {}
        if status.get("phase") in DONE_PHASES:
            break
        if now() >= deadline:
            raise TeacherLeaseError(
                f"workflow {name} did not finish within {timeout_s:g}s of "
                f"shutdown {strategy} (phase {status.get('phase')})"
            )
        sleep(_POLL_INTERVAL_S)
    kubectl.run("delete", "workflow", name, "--wait=true")
    return status


def holder_manifest(plan: TeacherRunPlan, template_name: str = RUNNER_TEMPLATE) -> dict:
    """A Workflow holding the teacher mutex until stopped or ``HOLD_DURATION``
    ends, then restoring serving through the template's own restore."""
    return {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {
            "generateName": "teacher-lease-",
            "namespace": plan.namespace,
            "labels": {LEASE_LABEL: "pytest"},
        },
        "spec": {
            "entrypoint": "hold",
            "onExit": "restore",
            "serviceAccountName": plan.service_account,
            "volumes": list(plan.volumes),
            "templates": [
                {
                    "name": "hold",
                    "synchronization": {"mutex": {"name": plan.mutex}},
                    "suspend": {"duration": HOLD_DURATION},
                },
                {
                    "name": "restore",
                    "steps": [
                        [
                            {
                                "name": RESTORE,
                                "templateRef": {
                                    "name": template_name,
                                    "template": RESTORE,
                                },
                            }
                        ]
                    ],
                },
            ],
        },
    }


class Kubectl:
    """kubectl against one context and namespace; every failure raises."""

    def __init__(self, context: str = KUBECTL_CONTEXT, namespace: str = NAMESPACE):
        self.context = context
        self.namespace = namespace

    def run(
        self, *args: str, stdin: str | None = None, timeout: float = _KUBECTL_TIMEOUT_S
    ) -> str:
        command = ["kubectl", "--context", self.context, "-n", self.namespace, *args]
        try:
            done = subprocess.run(
                command,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TeacherLeaseError(
                f"{' '.join(command)} did not finish within {timeout:g}s"
            ) from exc
        if done.returncode != 0:
            raise TeacherLeaseError(
                f"{' '.join(command)} exited {done.returncode}: {done.stderr.strip()}"
            )
        return done.stdout

    def json(self, *args: str) -> Any:
        return json.loads(self.run(*args, "-o", "json"))


def serving_replicas(
    kubectl: Kubectl, paused: tuple[ScaleStep, ...]
) -> dict[str, tuple[int, int]]:
    """Per paused deployment: ``(spec replicas, ready replicas)``."""
    result = {}
    for step in paused:
        deployment = kubectl.json("get", "deployment", step.deployment)
        result[step.deployment] = (
            deployment["spec"]["replicas"],
            deployment["status"].get("readyReplicas", 0),
        )
    return result


@dataclass
class _State:
    workflow: str = ""
    holders: list[str] = field(default_factory=list)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class TeacherLease:
    """One holder's share of the teacher lease."""

    def __init__(
        self,
        *,
        kubectl: Kubectl | None = None,
        template_name: str = RUNNER_TEMPLATE,
        state_dir: Path = LEASE_STATE_DIR,
        teacher_url: str | None = None,
        boot_deadline_seconds: float | None = None,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        from cogniverse_foundation.inference_specs import get_inference_service_spec
        from tests.utils.hermetic_llm import cluster_base_url

        spec = get_inference_service_spec("vllm_llm_teacher")
        self.kubectl = kubectl or Kubectl()
        self.template_name = template_name
        self.state_dir = state_dir
        self.holder_id = f"{os.getpid()}:{uuid.uuid4().hex}"
        self.teacher_url = (teacher_url or cluster_base_url(spec)).rstrip("/")
        self.teacher_model = spec.model_id
        self.boot_deadline_seconds = (
            spec.boot_deadline_seconds
            if boot_deadline_seconds is None
            else boot_deadline_seconds
        )
        self._now = now
        self._sleep = sleep
        self.plan: TeacherRunPlan | None = None
        self.workflow: str | None = None

    @contextmanager
    def _locked(self) -> Iterator[_State]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.state_dir / "lease.json"
        with open(self.state_dir / "lease.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = (
                _State(**json.loads(path.read_text())) if path.exists() else _State()
            )
            state.holders = [
                h for h in state.holders if _pid_alive(int(h.split(":", 1)[0]))
            ]
            try:
                yield state
            finally:
                pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                pending.write_text(json.dumps(asdict(state)))
                os.replace(pending, path)

    def acquire(self) -> bool:
        """Bring the teacher up, or join the lease already holding it.

        Returns False when the cluster serves the teacher outside any lease:
        its template declares no teacher run and the teacher answers, or the
        teacher is up and no Workflow claims the teacher mutex. Returns True
        once this holder shares a lease whose teacher answers. Raises :class:`TeacherLeaseRefused` when
        another Workflow holds or waits on the mutex, and
        :class:`TeacherLeaseError` (after restoring serving) when making room
        fails.
        """
        with self._locked() as state:
            template = self.kubectl.json("get", "workflowtemplate", self.template_name)
            if not declares_teacher_run(template):
                self._verify_teacher_answers()
                return False
            plan = self.plan = teacher_run_plan(template)
            claims = self._claims(plan)
            holding = {c.workflow for c in claims if c.state == "holding"}
            if state.workflow in holding and state.holders:
                state.holders.append(self.holder_id)
                self.workflow = state.workflow
                return True
            adopted = state.workflow if state.workflow in holding else None
            foreign = [c for c in claims if c.workflow != adopted]
            if foreign:
                raise TeacherLeaseRefused(
                    f"mutex {plan.mutex!r} is claimed by "
                    + ", ".join(
                        f"{c.workflow} ({c.state}, phase {c.phase})" for c in foreign
                    )
                    + "; an optimization run owns the teacher, so the session "
                    "does not scale it"
                )
            if adopted is None:
                teacher = self._deployment(plan.teacher.deployment)
                if teacher["spec"].get("replicas", 0) > 0:
                    return False
                adopted = self._create_holder(plan)
            state.workflow = adopted
            state.holders.append(self.holder_id)
            self.workflow = adopted
            try:
                self._run_groups(plan.make_room, run=adopted, failures=None)
                self._verify_teacher_answers()
            except BaseException as failure:
                state.holders.remove(self.holder_id)
                self.workflow = None
                try:
                    self._restore(plan, adopted)
                except TeacherLeaseError as restore_failure:
                    raise TeacherLeaseError(
                        f"making room for the teacher failed ({failure}) and "
                        f"restoring serving failed too: {restore_failure}"
                    ) from failure
                state.workflow = ""
                if not isinstance(failure, Exception):
                    raise
                raise TeacherLeaseError(
                    f"making room for the teacher failed and serving was "
                    f"restored: {type(failure).__name__}: {failure}"
                ) from failure
            return True

    def release(self) -> None:
        """Drop this holder; the last live holder restores serving."""
        if self.workflow is None:
            return
        with self._locked() as state:
            if self.holder_id in state.holders:
                state.holders.remove(self.holder_id)
            workflow, self.workflow = self.workflow, None
            if state.holders or state.workflow != workflow:
                return
            self._restore(self.plan, workflow)
            state.workflow = ""

    def _claims(self, plan: TeacherRunPlan) -> list[MutexClaim]:
        workflows = self.kubectl.json("get", "workflows")["items"]
        return mutex_claims(workflows, plan.namespace, plan.mutex)

    def _create_holder(self, plan: TeacherRunPlan) -> str:
        created = json.loads(
            self.kubectl.run(
                "create",
                "-f",
                "-",
                "-o",
                "json",
                stdin=json.dumps(holder_manifest(plan, self.template_name)),
            )
        )
        name = created["metadata"]["name"]
        deadline = self._now() + _HOLDER_CLAIM_TIMEOUT_S
        try:
            while True:
                claims = self._claims(plan)
                if [(c.workflow, c.state) for c in claims] == [(name, "holding")]:
                    return name
                if any(c.workflow != name for c in claims) or self._now() >= deadline:
                    raise TeacherLeaseRefused(
                        f"holder {name} did not take mutex {plan.mutex!r} alone "
                        f"within {_HOLDER_CLAIM_TIMEOUT_S:g}s; claims: "
                        + (
                            ", ".join(f"{c.workflow} ({c.state})" for c in claims)
                            or "none"
                        )
                    )
                self._sleep(_POLL_INTERVAL_S)
        except BaseException:
            # Nothing was paused yet, so the holder ends without its restore.
            end_workflow(
                self.kubectl,
                name,
                "Terminate",
                timeout_s=_HOLDER_EXIT_TIMEOUT_S,
                now=self._now,
                sleep=self._sleep,
            )
            raise

    def _run_groups(self, groups, *, run: str, failures: list[str] | None) -> None:
        """Run step groups in order, the waits included. A wait that runs out
        raises, or is recorded in ``failures`` when given."""
        for group in groups:
            for step in group:
                if isinstance(step, CliStep):
                    self._run_cli(step, run)
                elif isinstance(step, ScaleStep):
                    self.kubectl.run(
                        "scale",
                        f"deployment/{step.deployment}",
                        f"--replicas={step.replicas}",
                    )
                else:
                    try:
                        self._wait(step)
                    except TeacherLeaseError as exc:
                        if failures is None:
                            raise
                        failures.append(str(exc))

    def _wait(self, step: ReadyStep | GoneStep) -> None:
        if isinstance(step, ReadyStep):
            args = ["rollout", "status", f"deployment/{step.deployment}"]
        else:
            args = ["wait", "--for=delete", "pod", f"--selector={step.selector}"]
        self.kubectl.run(
            *args,
            f"--timeout={step.timeout_s:g}s",
            timeout=step.timeout_s + _KUBECTL_TIMEOUT_S,
        )

    def _restore(self, plan: TeacherRunPlan, workflow: str) -> None:
        """Run restore-serving with its waits, then end the holder.

        A teacher that does not stop raises with the paused services down and
        the holder still holding the mutex: starting them beside a running
        teacher overcommits the GPU pool.
        """
        stop_teacher, start_serving = plan.restore[:2], plan.restore[2:]
        self._run_groups(stop_teacher, run=workflow, failures=None)
        failures: list[str] = []
        try:
            self._run_groups(start_serving, run=workflow, failures=failures)
        except TeacherLeaseError as exc:
            failures.append(str(exc))
        self._end_holder(workflow)
        if failures:
            raise TeacherLeaseError(
                "the teacher stopped but restoring serving failed: "
                + "; ".join(failures)
            )

    def _end_holder(self, workflow: str) -> None:
        """Stop the holder and require its exit restore to have succeeded."""
        status = end_workflow(
            self.kubectl,
            workflow,
            "Stop",
            timeout_s=_HOLDER_EXIT_TIMEOUT_S,
            now=self._now,
            sleep=self._sleep,
        )
        exit_nodes = {
            node["displayName"]: (node["phase"], node.get("message", ""))
            for node in (status.get("nodes") or {}).values()
            if node.get("type") != "StepGroup"
        }
        failed = {
            name: outcome
            for name, outcome in exit_nodes.items()
            if outcome[0] != "Succeeded" and name not in (workflow, "hold")
        }
        if failed:
            raise TeacherLeaseError(
                f"holder {workflow}'s exit restore failed: {failed}"
            )

    def _deployment(self, name: str) -> dict:
        return self.kubectl.json("get", "deployment", name)

    def _run_cli(self, step: CliStep, run: str) -> None:
        """Run the step's module from this checkout against the cluster's
        backend at its host port, with the config the step mounts."""
        values = dict(step.env)
        backend = urlparse(values["BACKEND_URL"])
        port = self.host_port(backend.hostname or "", int(values["BACKEND_PORT"]))
        env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
        env["BACKEND_URL"] = f"{backend.scheme}://127.0.0.1"
        env["BACKEND_PORT"] = str(port)
        argv = step.argv(run)
        with tempfile.TemporaryDirectory(prefix="teacher-lease-") as cwd:
            if step.config_map:
                data = self.kubectl.json("get", "configmap", step.config_map)["data"]
                (Path(cwd) / "configs").mkdir()
                (Path(cwd) / "configs" / "config.json").write_text(
                    data[step.config_key]
                )
            try:
                done = subprocess.run(
                    argv,
                    cwd=cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=_CLI_TIMEOUT_S,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TeacherLeaseError(
                    f"{' '.join(argv[1:])} did not finish within {_CLI_TIMEOUT_S:g}s"
                ) from exc
        if done.returncode != 0:
            raise TeacherLeaseError(
                f"{' '.join(argv[1:])} exited {done.returncode}: "
                f"{done.stderr.strip()[-2000:]}"
            )

    def host_port(self, service: str, port: int) -> int:
        """The host port the e2e cluster publishes ``service:port`` at."""
        ports = self.kubectl.json("get", "service", service)["spec"]["ports"]
        node_ports = {p.get("nodePort") for p in ports if p["port"] == port}
        hosts = [h for h, node in E2E_HOST_PORTS.items() if node in node_ports]
        if len(hosts) != 1:
            raise TeacherLeaseError(
                f"service {service}:{port} (nodePorts {sorted(map(str, node_ports))}) "
                "has no single host port in tests/e2e/cluster.py E2E_HOST_PORTS"
            )
        return hosts[0]

    def _verify_teacher_answers(self) -> None:
        """Wait out the teacher's boot deadline for its model list, verify the
        exact model with the product's probe, then require one completion."""
        from cogniverse_foundation.config.unified_config import LLMEndpointConfig
        from cogniverse_runtime.inference_health_check import probe_service_model
        from cogniverse_runtime.optimization_cli import probe_teacher_endpoint

        deadline = self._now() + self.boot_deadline_seconds
        while (served := probe_service_model(self.teacher_url)) is None:
            if self._now() >= deadline:
                raise TeacherLeaseError(
                    f"teacher at {self.teacher_url} reported no model within its "
                    f"{self.boot_deadline_seconds:g}s boot deadline"
                )
            self._sleep(_POLL_INTERVAL_S)
        endpoint = LLMEndpointConfig(
            model=f"openai/{self.teacher_model}", api_base=f"{self.teacher_url}/v1"
        )
        probe_teacher_endpoint(endpoint, probe=lambda _url: served)
        answer = teacher_completion(self.teacher_url, self.teacher_model)
        if answer["model"] != self.teacher_model or len(answer["choices"]) != 1:
            raise TeacherLeaseError(f"teacher answered {answer!r}")


def teacher_completion(teacher_url: str, model: str) -> dict:
    """One single-token chat completion from the teacher; non-200 raises."""
    response = httpx.post(
        f"{teacher_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Say ready."}],
            "max_tokens": 1,
        },
        timeout=_COMPLETION_TIMEOUT_S,
    )
    if response.status_code != 200:
        raise TeacherLeaseError(
            f"teacher completion at {teacher_url} returned "
            f"{response.status_code}: {response.text[:500]}"
        )
    return response.json()


_SESSION_LOCK = threading.RLock()
_session: dict[str, Any] = {}
_RELEASE_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


def lease_teacher_for_session(factory: Callable[[], TeacherLease] = TeacherLease):
    """Acquire this process's teacher lease once; later calls re-raise the
    first acquire's failure instead of scaling the cluster again. A teacher
    named in ``INFERENCE_SERVICE_URLS`` is served elsewhere: nothing is leased.
    """
    from cogniverse_foundation.config.inference_service import (
        parse_inference_service_urls,
    )

    explicit = parse_inference_service_urls(os.environ.get("INFERENCE_SERVICE_URLS"))
    if explicit and "vllm_llm_teacher" in explicit:
        return None
    with _SESSION_LOCK:
        if "outcome" not in _session:
            lease = factory()
            try:
                lease.acquire()
            except Exception as exc:
                _session["outcome"] = exc
            else:
                _session["outcome"] = lease
                _install_release_paths()
        outcome = _session["outcome"]
    if isinstance(outcome, BaseException):
        raise outcome
    return outcome


def release_session_teacher() -> None:
    """Release this process's lease, if it holds one; idempotent."""
    with _SESSION_LOCK:
        lease = _session.get("outcome")
        if isinstance(lease, TeacherLease):
            _session["outcome"] = TeacherLeaseError(
                "this session released its teacher lease"
            )
    if isinstance(lease, TeacherLease):
        lease.release()


def _install_release_paths() -> None:
    """Release on interpreter exit and on SIGTERM/SIGHUP, then let the signal
    act as it would have."""
    atexit.register(release_session_teacher)
    if threading.current_thread() is not threading.main_thread():
        return
    for signum in _RELEASE_SIGNALS:
        previous = signal.getsignal(signum)

        def handler(received, frame, _previous=previous):
            release_session_teacher()
            signal.signal(
                received, _previous if _previous is not None else signal.SIG_DFL
            )
            os.kill(os.getpid(), received)

        signal.signal(signum, handler)
