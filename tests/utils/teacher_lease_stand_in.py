"""A stand-in for the on-demand teacher run, owned by the tests that lease it.

The teacher lease executes the steps a WorkflowTemplate declares for making
room for the teacher and restoring serving. A cluster that serves its teacher
outside the cluster deploys no such steps, so the lease's cluster tests build
their own: the chart's on-demand ``make-room-for-teacher`` and
``restore-serving`` steps, rendered for the cluster's namespace, driving stub
Deployments instead of the serving ones, under their own template name and
teacher mutex. The container templates (kubectl and the serving-pause CLI)
come from the deployed runner, so every step runs the images the cluster has.

The stub teacher is an OpenAI-shaped endpoint for the teacher's model. Its pod
is ready at once but reports no model until ``BOOT_SECONDS`` have passed, as a
vLLM pod does while it loads; every other stub is a sleeper. Everything the
stand-in creates carries :data:`STAND_IN_LABEL` and is deleted on exit.
"""

from __future__ import annotations

import copy
import json
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from tests.e2e.cluster import E2E_HOST_PORTS
from tests.utils.teacher_lease import (
    MAKE_ROOM,
    RESTORE,
    RUNNER_TEMPLATE,
    Kubectl,
    TeacherLeaseError,
    TeacherRunPlan,
    declares_teacher_run,
    teacher_run_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / "charts" / "cogniverse"
STAND_IN_LABEL = "cogniverse.io/teacher-lease-stand-in"
STAND_IN_INSTANCE = "teacher-lease-stand-in"
TEACHER_PORT = 8000
BOOT_SECONDS = 30
_RUNNER_ROLE = "cogniverse-workflow-submitter"
_CONTAINER_TEMPLATES = (
    "scale-deployment",
    "wait-pods-gone",
    "wait-ready",
    "serving-pause",
)
_READY_TIMEOUT_S = 180

TEACHER_SERVER = """
import json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ["MODEL"]
BOOTED_AT = time.monotonic() + float(os.environ["BOOT_SECONDS"])


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/ready":
            return self._send(200, {"status": "up"})
        if time.monotonic() < BOOTED_AT:
            return self._send(503, {"error": "loading"})
        if self.path == "/health":
            return self._send(200, {"model": MODEL})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        return self._send(404, {"error": self.path})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if time.monotonic() < BOOTED_AT:
            return self._send(503, {"error": "loading"})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": self.path})
        if body.get("model") != MODEL:
            return self._send(404, {"error": f"model {body.get('model')!r} does not exist"})
        limit = int(body.get("max_tokens") or 16)
        prompt = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        return self._send(200, {
            "id": "chatcmpl-stand-in",
            "object": "chat.completion",
            "model": MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Ready"},
                "finish_reason": "length" if limit <= 1 else "stop",
            }],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 1, "total_tokens": prompt + 1},
        })


ThreadingHTTPServer(("0.0.0.0", int(os.environ["PORT"])), Handler).serve_forever()
"""


@dataclass(frozen=True)
class StandIn:
    template_name: str
    teacher_url: str
    plan: TeacherRunPlan


def render_on_demand_runner(namespace: str) -> list[dict]:
    """Every object the chart renders for the k3s ROCm stack in ``namespace``,
    whose teacher runs on demand."""
    import yaml

    rendered = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART),
            "--namespace",
            namespace,
            "-f",
            str(CHART / "values.k3s.yaml"),
            "-f",
            str(CHART / "values.rocm.yaml"),
            "--set",
            "runtime.qualityMonitor.tenantId=teacher-lease-stand-in",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout
    return [doc for doc in yaml.safe_load_all(rendered) if doc]


def _selector_labels(selector: str) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in selector.split(","))


def _deployment_of(selector: str, deployments: list[dict]) -> str:
    wanted = _selector_labels(selector).items()
    matched = [
        d["metadata"]["name"]
        for d in deployments
        if wanted <= d["spec"]["template"]["metadata"].get("labels", {}).items()
    ]
    if len(matched) != 1:
        raise TeacherLeaseError(f"selector {selector!r} matches deployments {matched}")
    return matched[0]


def stand_in_manifests(
    rendered: list[dict],
    deployed: dict,
    *,
    run_id: str,
    node_port: int,
    teacher_model: str,
    boot_seconds: int = BOOT_SECONDS,
) -> tuple[list[dict], str]:
    """The stand-in's WorkflowTemplate, stub Deployments and teacher Service,
    and the template's name.

    ``rendered`` is the chart's on-demand render (its runner declares the
    teacher run, its runner role names the run's deployments); ``deployed``
    is the cluster's runner, whose container templates and config volume the
    stand-in reuses. The stand-in runs under its own service account, bound
    to the rendered runner role with the stubs' names.
    """
    runner = next(
        d
        for d in rendered
        if d["kind"] == "WorkflowTemplate" and d["metadata"]["name"] == RUNNER_TEMPLATE
    )
    if not declares_teacher_run(runner):
        raise TeacherLeaseError("the chart's on-demand render declares no teacher run")
    deployments = [d for d in rendered if d["kind"] == "Deployment"]
    namespace = runner["metadata"]["namespace"]
    rendered_templates = {t["name"]: t for t in runner["spec"]["templates"]}
    deployed_templates = {t["name"]: t for t in deployed["spec"]["templates"]}
    name = f"lease-stand-in-{run_id}"
    labels = {STAND_IN_LABEL: run_id}

    def stub(deployment: str) -> str:
        return f"lease-{run_id}-{deployment.removeprefix('cogniverse-')}"

    def stub_selector(deployment: str) -> str:
        return (
            f"app.kubernetes.io/instance={STAND_IN_INSTANCE},"
            f"app.kubernetes.io/component={stub(deployment)}"
        )

    def steps_of(template_name: str) -> dict:
        template = copy.deepcopy(rendered_templates[template_name])
        for group in template["steps"]:
            for step in group:
                for parameter in step.get("arguments", {}).get("parameters", []):
                    if parameter["name"] == "deployment":
                        parameter["value"] = stub(parameter["value"])
                    elif parameter["name"] == "selector":
                        parameter["value"] = stub_selector(
                            _deployment_of(parameter["value"], deployments)
                        )
        return template

    make_room = steps_of(MAKE_ROOM)
    restore = steps_of(RESTORE)
    restore["synchronization"] = {"mutex": {"name": name}}

    pause = copy.deepcopy(deployed_templates["serving-pause"])
    rendered_args = rendered_templates["serving-pause"]["container"]["args"]
    services = rendered_args[rendered_args.index("--services") + 1].split(",")
    args = pause["container"]["args"]
    args[args.index("--services") + 1] = ",".join(
        f"stand_in_{run_id}_{service}" for service in services
    )
    mounted = {m["name"] for m in pause["container"].get("volumeMounts", [])}
    template = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "WorkflowTemplate",
        "metadata": {"name": name, "namespace": namespace, "labels": labels},
        "spec": {
            "serviceAccountName": name,
            "volumes": [
                v for v in deployed["spec"].get("volumes", []) if v["name"] in mounted
            ],
            "templates": [
                {
                    "name": "teacher-run",
                    "synchronization": {"mutex": {"name": name}},
                    "steps": [
                        [
                            {
                                "name": "make-room",
                                "templateRef": {"name": name, "template": MAKE_ROOM},
                            }
                        ]
                    ],
                },
                make_room,
                restore,
                pause,
                *(
                    copy.deepcopy(deployed_templates[t])
                    for t in _CONTAINER_TEMPLATES[:3]
                ),
            ],
        },
    }

    image = pause["container"]["image"]
    scaled = [
        {p["name"]: p["value"] for p in step["arguments"]["parameters"]}
        for group in restore["steps"]
        for step in group
        if step["template"] == "scale-deployment"
    ]
    restored = {s["deployment"]: int(s["replicas"]) for s in scaled}
    teacher = next(name for name, replicas in restored.items() if replicas == 0)

    def deployment(stub_name: str, replicas: int, container: dict) -> dict:
        pod_labels = {
            **labels,
            "app.kubernetes.io/instance": STAND_IN_INSTANCE,
            "app.kubernetes.io/component": stub_name,
        }
        return {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": stub_name, "namespace": namespace, "labels": labels},
            "spec": {
                "replicas": replicas,
                "selector": {"matchLabels": pod_labels},
                "template": {
                    "metadata": {"labels": pod_labels},
                    "spec": {
                        "terminationGracePeriodSeconds": 1,
                        "containers": [
                            {
                                "name": "stand-in",
                                "image": image,
                                "imagePullPolicy": "IfNotPresent",
                                "resources": {
                                    "requests": {"cpu": "10m", "memory": "48Mi"},
                                    "limits": {"memory": "96Mi"},
                                },
                                **container,
                            }
                        ],
                    },
                },
            },
        }

    # The runner's own role, as the chart renders it for an on-demand teacher,
    # naming the stubs: in-cluster steps may scale exactly the run's
    # deployments, as a real runner may.
    role = next(
        d
        for d in rendered
        if d["kind"] == "Role" and d["metadata"]["name"] == _RUNNER_ROLE
    )
    rules = copy.deepcopy(role["rules"])
    for rule in rules:
        if "resourceNames" in rule:
            rule["resourceNames"] = [stub(n) for n in rule["resourceNames"]]
    access = [
        {
            "apiVersion": "v1",
            "kind": "ServiceAccount",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "Role",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "rules": rules,
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "Role",
                "name": name,
            },
            "subjects": [
                {"kind": "ServiceAccount", "name": name, "namespace": namespace}
            ],
        },
    ]

    sleeper = {"command": ["python", "-c", "import time; time.sleep(10**9)"]}
    manifests = [*access, template]
    for stub_name, replicas in restored.items():
        if stub_name == teacher:
            continue
        manifests.append(deployment(stub_name, replicas, sleeper))
    manifests.append(
        deployment(
            teacher,
            0,
            {
                "command": ["python", "-c", TEACHER_SERVER],
                "env": [
                    {"name": "MODEL", "value": teacher_model},
                    {"name": "BOOT_SECONDS", "value": str(boot_seconds)},
                    {"name": "PORT", "value": str(TEACHER_PORT)},
                ],
                "ports": [{"name": "http", "containerPort": TEACHER_PORT}],
                "readinessProbe": {
                    "httpGet": {"path": "/ready", "port": TEACHER_PORT},
                    "periodSeconds": 1,
                },
            },
        )
    )
    manifests.append(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": teacher, "namespace": namespace, "labels": labels},
            "spec": {
                "type": "NodePort",
                "selector": {
                    "app.kubernetes.io/instance": STAND_IN_INSTANCE,
                    "app.kubernetes.io/component": teacher,
                },
                "ports": [
                    {
                        "name": "http",
                        "port": TEACHER_PORT,
                        "targetPort": TEACHER_PORT,
                        "nodePort": node_port,
                    }
                ],
            },
        }
    )
    return manifests, name


def free_node_port(services: list[dict]) -> tuple[int, int]:
    """A node port the host reaches (``E2E_HOST_PORTS``) that none of
    ``services`` uses, and the host port it is published at."""
    used = {
        port.get("nodePort")
        for service in services
        for port in service["spec"].get("ports", [])
    }
    free = sorted(
        (node, host)
        for host, node in E2E_HOST_PORTS.items()
        if 29000 < node < 30000 and node not in used
    )
    if not free:
        raise TeacherLeaseError(
            "every inference node port in tests/e2e/cluster.py E2E_HOST_PORTS is "
            "taken; the stand-in teacher needs one"
        )
    return free[0]


def delete_stand_ins(kubectl: Kubectl, run_id: str | None = None) -> None:
    """Delete what a stand-in created: one run's, or every run's."""
    selector = f"{STAND_IN_LABEL}={run_id}" if run_id else STAND_IN_LABEL
    kubectl.run(
        "delete",
        "workflowtemplates,deployments,services,rolebindings,roles,serviceaccounts",
        "-l",
        selector,
        "--wait=true",
        "--ignore-not-found",
        timeout=_READY_TIMEOUT_S,
    )


@contextmanager
def teacher_stand_in(
    kubectl: Kubectl, *, teacher_model: str, boot_seconds: int = BOOT_SECONDS
) -> Iterator[StandIn]:
    """Create the stand-in, wait for its paused services to be serving, yield
    it, and delete it whatever the outcome."""
    delete_stand_ins(kubectl)
    run_id = uuid.uuid4().hex[:6]
    node_port, host_port = free_node_port(
        kubectl.json("get", "services", "-A")["items"]
    )
    manifests, name = stand_in_manifests(
        render_on_demand_runner(kubectl.namespace),
        kubectl.json("get", "workflowtemplate", RUNNER_TEMPLATE),
        run_id=run_id,
        node_port=node_port,
        teacher_model=teacher_model,
        boot_seconds=boot_seconds,
    )
    try:
        kubectl.run(
            "create",
            "-f",
            "-",
            stdin=json.dumps({"apiVersion": "v1", "kind": "List", "items": manifests}),
        )
        for manifest in manifests:
            if manifest["kind"] == "Deployment" and manifest["spec"]["replicas"] > 0:
                kubectl.run(
                    "rollout",
                    "status",
                    f"deployment/{manifest['metadata']['name']}",
                    f"--timeout={_READY_TIMEOUT_S}s",
                    timeout=_READY_TIMEOUT_S + 30,
                )
        plan = teacher_run_plan(kubectl.json("get", "workflowtemplate", name))
        yield StandIn(
            template_name=name,
            teacher_url=f"http://127.0.0.1:{host_port}",
            plan=plan,
        )
    finally:
        delete_stand_ins(kubectl, run_id)
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while kubectl.run(
            "get", "pods", "-l", f"{STAND_IN_LABEL}={run_id}", "-o", "name"
        ).strip():
            if time.monotonic() >= deadline:
                raise TeacherLeaseError(f"stand-in {run_id}'s pods did not exit")
            time.sleep(2)
