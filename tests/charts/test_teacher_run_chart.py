"""The on-demand teacher as the chart renders it.

With ``inference.vllm_llm_teacher`` at ``replicaCount: 0`` (the ROCm overlay)
a run in a mode that calls the teacher stops the paused services, starts the
teacher, runs, and restores both on exit, holding one mutex from making room
until its restore. Nothing routes to the teacher outside a run.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / "charts" / "cogniverse"
CLI = REPO_ROOT / "libs/runtime/cogniverse_runtime/optimization_cli.py"
ROCM = ("values.k3s.yaml", "values.rocm.yaml")
TEACHER_MODES = [
    "entity-extraction",
    "profile",
    "routing",
    "simba",
    "triggered",
    "unified",
]
RUNNER = "cogniverse-optimization-runner"
TEACHER = "cogniverse-vllm-llm-teacher"
PAUSED = [
    ("cogniverse-vllm-colpali", "1"),
    ("cogniverse-vllm-omni-embed", "1"),
    ("cogniverse-vllm-asr", "1"),
    ("cogniverse-ingestor", "2"),
]
WORKFLOW_ARGUMENTS = [
    {"name": name, "value": f"{{{{workflow.parameters.{name}}}}}"}
    for name in (
        "mode",
        "tenant-id",
        "lookback-hours",
        "agents",
        "trigger-dataset",
        "options",
    )
]
MODE_IS_TEACHER = (
    "'{{workflow.parameters.mode}}' =~ "
    "'^(entity-extraction|profile|routing|simba|triggered|unified)$'"
)


def _render(*sets: str, values=ROCM) -> list:
    args = ["helm", "template", "cogniverse", str(CHART)]
    for name in values:
        args += ["-f", str(CHART / name)]
    for s in sets:
        args += ["--set", s]
    out = subprocess.run(args, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def _one(docs, kind, name):
    found = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    assert len(found) == 1, (kind, name, len(found))
    return found[0]


def _templates(spec) -> dict:
    return {t["name"]: t for t in spec["templates"]}


def _scale(name: str, deployment: str, replicas: str) -> dict:
    return {
        "name": name,
        "template": "scale-deployment",
        "arguments": {
            "parameters": [
                {"name": "deployment", "value": deployment},
                {"name": "replicas", "value": replicas},
            ]
        },
    }


def _pause_step(name: str, mode: str) -> dict:
    return {
        "name": name,
        "template": "serving-pause",
        "arguments": {"parameters": [{"name": "mode", "value": mode}]},
    }


def _runtime_env(docs) -> dict:
    runtime = _one(docs, "Deployment", "cogniverse-runtime")
    container = runtime["spec"]["template"]["spec"]["containers"][0]
    return {e["name"]: e.get("value") for e in container["env"]}


def modes_reaching(source: str, target: str) -> set[str]:
    """The ``--mode`` values whose dispatch branch calls ``target``, directly
    or through functions defined in ``source``."""
    tree = ast.parse(source)
    defs = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def called(node) -> set[str]:
        return {
            n.func.id
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }

    reaching: dict[str, bool] = {}

    def reaches(name: str, seen: frozenset = frozenset()) -> bool:
        if name == target:
            return True
        if name not in defs or name in seen:
            return False
        if name not in reaching:
            reaching[name] = any(reaches(c, seen | {name}) for c in called(defs[name]))
        return reaching[name]

    modes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Attribute)
            and test.left.attr == "mode"
        ):
            continue
        right = test.comparators[0]
        if isinstance(test.ops[0], ast.Eq) and isinstance(right, ast.Constant):
            names = [right.value]
        elif isinstance(test.ops[0], ast.In) and isinstance(right, ast.Tuple):
            names = [e.value for e in right.elts]
        else:
            continue
        if any(reaches(c) for stmt in node.body for c in called(stmt)):
            modes.update(names)
    return modes


def test_the_detector_follows_calls_through_helpers_and_ignores_other_modes():
    source = """
def teacher(): pass
def helper(): return teacher()
def run_a(): return helper()
def run_b(): return 1
def _run_mode(args):
    if args.mode == "a":
        run_a()
    elif args.mode in ("b", "c"):
        run_b()
    elif args.mode == "d":
        helper()
"""
    assert modes_reaching(source, "teacher") == {"a", "d"}


def test_the_teacher_modes_are_exactly_the_modes_that_call_the_teacher():
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    shipped = values["argo"]["optimization"]["teacherRun"]["modes"]
    reached = modes_reaching(CLI.read_text(), "resolve_teacher_endpoint")
    assert sorted(shipped) == sorted(reached) == TEACHER_MODES


def test_a_teacher_mode_makes_room_runs_and_restores_under_one_mutex():
    docs = _render()
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)
    mutex = {"mutex": {"name": "optimization-teacher"}}

    assert spec["entrypoint"] == "optimize"
    assert spec["onExit"] == "restore-after-optimize"
    assert spec["synchronization"] == {
        "mutex": {"name": "optimize-{{workflow.parameters.tenant-id}}"}
    }
    assert templates["optimize"]["steps"] == [
        [
            {
                "name": "with-teacher",
                "when": MODE_IS_TEACHER,
                "template": "teacher-run",
            },
            {
                "name": "run-optimizer",
                "when": MODE_IS_TEACHER.replace("=~", "!~"),
                "template": "run-optimizer",
                "arguments": {"parameters": WORKFLOW_ARGUMENTS},
            },
        ]
    ]
    assert templates["teacher-run"] == {
        "name": "teacher-run",
        "synchronization": mutex,
        "steps": [
            [
                {
                    "name": "make-room",
                    "templateRef": {
                        "name": RUNNER,
                        "template": "make-room-for-teacher",
                    },
                }
            ],
            [
                {
                    "name": "run-optimizer",
                    "template": "run-optimizer",
                    "arguments": {"parameters": WORKFLOW_ARGUMENTS},
                }
            ],
        ],
    }
    assert templates["make-room-for-teacher"]["steps"] == [
        [_pause_step("record-pause", "pause-serving")],
        [_scale(f"stop-{d}", d, "0") for d, _ in PAUSED],
        [_scale("start-teacher", TEACHER, "1")],
    ]
    assert templates["restore-after-optimize"]["steps"] == [
        [
            {
                "name": "restore-serving",
                "when": MODE_IS_TEACHER,
                "templateRef": {"name": RUNNER, "template": "restore-serving"},
            }
        ]
    ]
    assert templates["restore-serving"]["synchronization"] == mutex
    assert templates["restore-serving"]["steps"] == [
        [_scale("stop-teacher", TEACHER, "0")],
        [_scale(f"start-{d}", d, replicas) for d, replicas in PAUSED],
        [_pause_step("clear-pause", "resume-serving")],
    ]
    pause = templates["serving-pause"]["container"]
    assert (pause["command"], pause["args"]) == (
        ["python", "-m", "cogniverse_runtime.optimization_cli"],
        [
            "--mode",
            "{{inputs.parameters.mode}}",
            "--run",
            "{{workflow.name}}",
            "--services",
            "vllm_colpali,vllm_omni_embed,vllm_asr",
        ],
    )
    assert templates["scale-deployment"]["container"] == {
        "image": "rancher/kubectl:v1.33.9",
        "command": ["kubectl"],
        "args": [
            "scale",
            "deployment/{{inputs.parameters.deployment}}",
            "--replicas={{inputs.parameters.replicas}}",
            "-n",
            "default",
        ],
    }


def test_the_restore_counts_follow_the_chart_replica_counts():
    docs = _render("ingestor.replicaCount=3", "inference.vllm_omni_embed.enabled=false")
    templates = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])
    assert templates["restore-serving"]["steps"][1] == [
        _scale("start-cogniverse-vllm-colpali", "cogniverse-vllm-colpali", "1"),
        _scale("start-cogniverse-vllm-asr", "cogniverse-vllm-asr", "1"),
        _scale("start-cogniverse-ingestor", "cogniverse-ingestor", "3"),
    ]


def test_the_workflow_account_may_scale_exactly_the_teacher_and_the_paused():
    docs = _render()
    rules = _one(docs, "Role", "cogniverse-workflow-submitter")["rules"]
    scale = [r for r in rules if "deployments/scale" in r["resources"]]
    assert scale == [
        {
            "apiGroups": ["apps"],
            "resources": ["deployments/scale"],
            "resourceNames": [TEACHER] + [d for d, _ in PAUSED],
            "verbs": ["get", "patch"],
        }
    ]


def test_the_weekly_optimization_holds_the_teacher_from_making_room_to_restore():
    docs = _render()
    spec = _one(docs, "CronWorkflow", "cogniverse-agent-optimization")["spec"][
        "workflowSpec"
    ]
    templates = _templates(spec)
    assert spec["onExit"] == "restore-serving"
    body = templates["optimize-all-agents"]
    assert body["synchronization"] == {"mutex": {"name": "optimization-teacher"}}
    assert body["steps"][0] == [
        {
            "name": "make-room",
            "templateRef": {"name": RUNNER, "template": "make-room-for-teacher"},
        }
    ]
    assert [s["name"] for s in body["steps"][1]] == [
        "gateway-thresholds",
        "entity-extraction",
        "simba",
        "profile-ground-truth",
    ]
    assert templates["restore-serving"]["steps"] == [
        [
            {
                "name": "restore-serving",
                "templateRef": {"name": RUNNER, "template": "restore-serving"},
            }
        ]
    ]


def test_nothing_routes_to_an_on_demand_teacher():
    docs = _render()
    env = _runtime_env(docs)
    urls = json.loads(env["INFERENCE_SERVICE_URLS"])
    assert "vllm_llm_teacher" not in urls
    config = json.loads(
        _one(docs, "ConfigMap", "cogniverse-config")["data"]["config.json"]
    )
    assert config["llm_config"]["teacher"]["api_base"] == (
        "http://cogniverse-vllm-llm-teacher:8000/v1"
    )
    assert _one(docs, "Deployment", TEACHER)["spec"]["replicas"] == 0


def test_the_startup_sequence_skips_the_on_demand_teacher():
    docs = _render()
    colpali = _one(docs, "Deployment", "cogniverse-vllm-colpali")
    init = colpali["spec"]["template"]["spec"].get("initContainers") or []
    assert [c["name"] for c in init] == ["model-warm"]


def test_a_resident_teacher_runs_every_mode_directly_and_is_routed_to():
    docs = _render("inference.vllm_llm_teacher.replicaCount=1")
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)
    assert "onExit" not in spec
    assert templates["optimize"]["steps"] == [
        [
            {
                "name": "run-optimizer",
                "template": "run-optimizer",
                "arguments": {"parameters": WORKFLOW_ARGUMENTS},
            }
        ]
    ]
    assert {"teacher-run", "make-room-for-teacher", "restore-serving"} & set(
        templates
    ) == set()
    rules = _one(docs, "Role", "cogniverse-workflow-submitter")["rules"]
    assert [r for r in rules if "deployments/scale" in r["resources"]] == []
    urls = json.loads(_runtime_env(docs)["INFERENCE_SERVICE_URLS"])
    assert urls["vllm_llm_teacher"] == "http://cogniverse-vllm-llm-teacher:8000"
