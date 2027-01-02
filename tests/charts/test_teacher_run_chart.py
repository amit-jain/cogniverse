"""The serving leases as the chart renders them: the on-demand teacher run
and the GPU run.

With ``inference.vllm_llm_teacher`` at ``replicaCount: 0`` (the ROCm overlay)
a run in a mode that calls the teacher stops the paused services, starts the
teacher, runs, and restores both on exit, holding one mutex from making room
until its restore. Nothing routes to the teacher outside a run. A run in a
GPU mode (``argo.optimization.gpuRun``, enabled by the ROCm overlay where the
gliclass router service runs) stops the same services under the same mutex,
trains in the trainer image on the node's GPU, and restores them.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import yaml

from cogniverse_foundation.config.text_embedding import embedding_service_spec
from tests.fixtures.chart_models import TEXT_MODELS_ON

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
    ("cogniverse-vllm-asr", "1"),
    ("cogniverse-pplx-page-embed", "1"),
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
GPU_MODES = ["router-adapter"]
MODE_IS_GPU = "'{{workflow.parameters.mode}}' =~ '^(router-adapter)$'"
MODE_IS_LEASE = (
    "'{{workflow.parameters.mode}}' =~ "
    "'^(entity-extraction|profile|routing|simba|triggered|unified|router-adapter)$'"
)
TRAINER_IMAGE = "cogniverse/finetuning-rocm:0.1.0-dev"
OPEN_CORPUS_URI = "s3://cogniverse-adapters/open-router-corpus"
MIRROR_JOB = "cogniverse-open-corpus-mirror"
REAPER = "cogniverse-serving-pause-reaper"
LABEL_STEP = {
    "name": "profile-labels",
    "when": "'{{workflow.parameters.mode}}' =~ '^(profile|routing|unified)$'",
    "template": "run-optimizer",
    "arguments": {
        "parameters": WORKFLOW_ARGUMENTS + [{"name": "stage", "value": "labels"}]
    },
}
GOLDEN_STEP = {
    "name": "golden-eval",
    "when": "'{{workflow.parameters.mode}}' == 'triggered'",
    "template": "run-optimizer",
    "arguments": {
        "parameters": WORKFLOW_ARGUMENTS + [{"name": "stage", "value": "eval"}]
    },
}
SELECTORS = [
    f"app.kubernetes.io/instance=cogniverse,app.kubernetes.io/component={component}"
    for component in (
        "inference-vllm_asr",
        "inference-pplx_page_embed",
        "ingestor",
    )
]


def _render(*sets: str, values=ROCM) -> list:
    args = ["helm", "template", "cogniverse", str(CHART)]
    for name in values:
        args += ["-f", str(CHART / name)]
    for s in sets:
        args += ["--set", s]
    out = subprocess.run(args, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def _refusal(*sets: str) -> str:
    """The message the chart refuses the ROCm values with."""
    args = ["helm", "template", "cogniverse", str(CHART)]
    for name in ROCM:
        args += ["-f", str(CHART / name)]
    for s in sets:
        args += ["--set", s]
    out = subprocess.run(args, capture_output=True, text=True, check=False)
    assert out.returncode != 0, "chart rendered instead of refusing"
    return out.stderr.splitlines()[0].split("): ", 1)[1]


def _pause_lists() -> dict[str, list[str]]:
    """argo.optimization.teacherRun.pauses of every values file that sets it."""
    lists = {}
    for path in sorted(CHART.glob("values*.yaml")):
        values = yaml.safe_load(path.read_text()) or {}
        run = ((values.get("argo") or {}).get("optimization") or {}).get(
            "teacherRun"
        ) or {}
        if "pauses" in run:
            lists[path.name] = run["pauses"]
    return lists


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


def _wait(name: str, template: str, parameter: str, value: str) -> dict:
    return {
        "name": name,
        "template": template,
        "arguments": {"parameters": [{"name": parameter, "value": value}]},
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


def _called(node) -> set[str]:
    """Names ``node`` calls or hands on to be called (``to_thread(fn)``)."""
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def function_reaches(source: str, start: str, target: str) -> bool:
    """Whether ``start`` calls ``target``, directly or through functions
    defined in ``source``."""
    defs = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    seen: set[str] = set()
    pending = [start]
    while pending:
        name = pending.pop()
        if name == target:
            return True
        if name in seen or name not in defs:
            continue
        seen.add(name)
        pending.extend(_called(defs[name]))
    return False


def modes_reaching(source: str, target: str) -> set[str]:
    """The ``--mode`` values whose dispatch branch calls ``target``, directly
    or through functions defined in ``source``."""
    tree = ast.parse(source)
    called = _called

    def reaches(name: str) -> bool:
        return function_reaches(source, name, target)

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


def test_the_reach_detector_follows_helpers_and_stops_at_other_functions():
    source = """
def search(): pass
def label(): return helper()
def helper(): return search()
def threaded(): return to_thread(helper, 1)
def train(): return compile_it()
def compile_it(): return 1
"""
    assert function_reaches(source, "label", "search") is True
    assert function_reaches(source, "threaded", "search") is True
    assert function_reaches(source, "train", "search") is False


# Training entry points a teacher run executes while the query encoders are
# stopped, and the stages that run while they serve.
TEACHER_STAGE_ENTRYPOINTS = (
    "run_profile_optimization",
    "run_module_optimization",
    "run_triggered_optimization",
    "run_simba_optimization",
    "run_entity_extraction_optimization",
)


def test_no_teacher_stage_searches_and_the_serving_stages_do():
    source = CLI.read_text()
    for entrypoint in TEACHER_STAGE_ENTRYPOINTS:
        for target in ("SearchService", "QualityMonitor"):
            assert function_reaches(source, entrypoint, target) is False, (
                entrypoint,
                target,
            )
    assert function_reaches(source, "run_profile_labels", "SearchService") is True
    assert (
        function_reaches(source, "run_triggered_evaluation", "QualityMonitor") is True
    )
    for stage in ("run_profile_labels", "run_triggered_evaluation"):
        assert function_reaches(source, stage, "resolve_teacher_endpoint") is False


def test_the_chart_stage_modes_are_the_clis():
    from cogniverse_runtime.optimization_cli import STAGE_MODES

    docs = _render()
    optimize = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])["optimize"]
    by_name = {step["name"]: step for group in optimize["steps"] for step in group}
    labels = sorted(STAGE_MODES["labels"])
    (golden,) = sorted(STAGE_MODES["eval"])
    assert by_name["profile-labels"]["when"] == (
        f"'{{{{workflow.parameters.mode}}}}' =~ '^({'|'.join(labels)})$'"
    )
    assert by_name["golden-eval"]["when"] == (
        f"'{{{{workflow.parameters.mode}}}}' == '{golden}'"
    )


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
        [LABEL_STEP],
        [
            {
                "name": "with-teacher",
                "when": MODE_IS_TEACHER,
                "template": "teacher-run",
            },
            {
                "name": "with-gpu",
                "when": MODE_IS_GPU,
                "template": "gpu-run",
            },
            {
                "name": "run-optimizer",
                "when": MODE_IS_LEASE.replace("=~", "!~"),
                "template": "run-optimizer",
                "arguments": {"parameters": WORKFLOW_ARGUMENTS},
            },
        ],
        [
            {
                "name": "restore-serving",
                "when": MODE_IS_LEASE,
                "templateRef": {"name": RUNNER, "template": "restore-serving"},
            }
        ],
        [GOLDEN_STEP],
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
    servers, ingestor = PAUSED[:-1], PAUSED[-1]
    assert templates["make-room-for-teacher"]["steps"] == [
        [_pause_step("record-pause", "pause-serving")],
        [_scale(f"stop-{ingestor[0]}", ingestor[0], "0")],
        [_wait(f"gone-{ingestor[0]}", "wait-pods-gone", "selector", SELECTORS[-1])],
        [_scale(f"stop-{d}", d, "0") for d, _ in servers],
        [
            _wait(f"gone-{d}", "wait-pods-gone", "selector", selector)
            for (d, _), selector in zip(servers, SELECTORS[:-1])
        ],
        [_scale("start-teacher", TEACHER, "1")],
        [_wait("wait-teacher", "wait-ready", "deployment", TEACHER)],
    ]
    assert templates["restore-after-optimize"]["steps"] == [
        [
            {
                "name": "restore-serving",
                "when": MODE_IS_LEASE,
                "templateRef": {"name": RUNNER, "template": "restore-serving"},
            }
        ]
    ]
    assert templates["restore-serving"]["synchronization"] == mutex
    assert templates["restore-serving"]["steps"] == [
        [_scale("stop-teacher", TEACHER, "0")],
        [
            _wait(
                "teacher-gone",
                "wait-pods-gone",
                "selector",
                "app.kubernetes.io/instance=cogniverse,"
                "app.kubernetes.io/component=inference-vllm_llm_teacher",
            )
        ],
        [_scale(f"start-{d}", d, replicas) for d, replicas in servers],
        [_wait(f"wait-{d}", "wait-ready", "deployment", d) for d, _ in servers],
        [_scale(f"start-{ingestor[0]}", ingestor[0], ingestor[1])],
        [_wait(f"wait-{ingestor[0]}", "wait-ready", "deployment", ingestor[0])],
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
            "vllm_asr,pplx_page_embed",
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
    assert templates["wait-ready"]["container"] == {
        "image": "rancher/kubectl:v1.33.9",
        "command": ["kubectl"],
        "args": [
            "rollout",
            "status",
            "deployment/{{inputs.parameters.deployment}}",
            "--timeout=30m",
            "-n",
            "default",
        ],
    }
    assert templates["wait-pods-gone"]["container"] == {
        "image": "rancher/kubectl:v1.33.9",
        "command": ["kubectl"],
        "args": [
            "wait",
            "--for=delete",
            "pod",
            "--selector={{inputs.parameters.selector}}",
            "--timeout=30m",
            "-n",
            "default",
        ],
    }
    optimizer = templates["run-optimizer"]
    assert optimizer["inputs"]["parameters"][-1] == {"name": "stage", "value": "train"}
    args = optimizer["container"]["args"]
    assert args[args.index("--stage") : args.index("--outcome-file")] == [
        "--stage",
        "{{inputs.parameters.stage}}",
        "--run",
        "{{workflow.name}}",
    ]


def test_the_restore_counts_follow_the_chart_replica_counts():
    # A release on the opt-in text models in vllm_omni_embed's place: every
    # default that encodes on it goes with it, and a teacher run keeps
    # DenseOn, which embeds its text, up. A pro pod is stopped and started
    # with the rest.
    docs = _render(
        "ingestor.replicaCount=3",
        "inference.vllm_llm_pro.enabled=true",
        *TEXT_MODELS_ON,
        "config.embeddingModel=lightonai/DenseOn",
        "argo.optimization.teacherRun.pauses={vllm_colpali,vllm_llm_pro,"
        "vllm_asr,code_colbert_pylate,pplx_page_embed,ingestor}",
        "config.defaultProfiles.code=code_lateon_mv",
        "inference.vllm_omni_embed.enabled=false",
        "config.defaultProfiles.video=",
        "config.defaultProfiles.image=",
        "config.defaultProfiles.audio=audio_clap_semantic",
        "config.defaultProfiles.document=document_text_semantic",
        "config.defaultProfilesBeside.document=null",
    )
    templates = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])
    assert templates["restore-serving"]["steps"][2] == [
        _scale("start-cogniverse-vllm-llm-pro", "cogniverse-vllm-llm-pro", "1"),
        _scale("start-cogniverse-vllm-asr", "cogniverse-vllm-asr", "1"),
        _scale(
            "start-cogniverse-code-colbert-pylate",
            "cogniverse-code-colbert-pylate",
            "1",
        ),
        _scale("start-cogniverse-pplx-page-embed", "cogniverse-pplx-page-embed", "1"),
    ]
    assert [s["name"] for s in templates["restore-serving"]["steps"][3]] == [
        "wait-cogniverse-vllm-llm-pro",
        "wait-cogniverse-vllm-asr",
        "wait-cogniverse-code-colbert-pylate",
        "wait-cogniverse-pplx-page-embed",
    ]
    assert templates["restore-serving"]["steps"][4] == [
        _scale("start-cogniverse-ingestor", "cogniverse-ingestor", "3"),
    ]
    assert [s["name"] for s in templates["restore-serving"]["steps"][5]] == [
        "wait-cogniverse-ingestor",
    ]


def test_without_an_ingestor_the_teacher_run_pauses_only_the_model_services():
    docs = _render("ingestor.enabled=false")
    templates = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])
    names = {
        name: [[step["name"] for step in group] for group in templates[name]["steps"]]
        for name in ("make-room-for-teacher", "restore-serving")
    }
    servers = [d for d, _ in PAUSED[:-1]]

    assert names == {
        "make-room-for-teacher": [
            ["record-pause"],
            [f"stop-{d}" for d in servers],
            [f"gone-{d}" for d in servers],
            ["start-teacher"],
            ["wait-teacher"],
        ],
        "restore-serving": [
            ["stop-teacher"],
            ["teacher-gone"],
            [f"start-{d}" for d in servers],
            [f"wait-{d}" for d in servers],
            ["clear-pause"],
        ],
    }


def test_no_teacher_run_pauses_the_service_that_embeds_text():
    """A teacher run embeds text (memories, distilled strategies) with the
    configured embedding model, so no values file may pause its service."""
    config = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    embedder = embedding_service_spec(config["embedding_model"]).name

    assert {name: embedder in pauses for name, pauses in _pause_lists().items()} == {
        "values.yaml": False
    }


def test_the_chart_refuses_a_teacher_run_that_pauses_the_text_embedder():
    """A pause list naming the service that serves config.embeddingModel
    fails the render, whichever model that is."""
    shipped = _refusal(
        "argo.optimization.teacherRun.pauses={vllm_llm_pro,vllm_omni_embed}"
    )
    moved = _refusal(
        "config.embeddingModel=lightonai/DenseOn", "inference.denseon.enabled=true"
    )

    assert (shipped, moved) == (
        "argo.optimization.teacherRun.pauses names vllm_omni_embed, which serves "
        "config.embeddingModel=google/embeddinggemma-2: an optimization run "
        "embeds text with it",
        "argo.optimization.teacherRun.pauses names denseon, which serves "
        "config.embeddingModel=lightonai/DenseOn: an optimization run embeds "
        "text with it",
    )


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
    watched = [r for r in rules if "watch" in r["verbs"]]
    assert watched == [
        {
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "resourceNames": [TEACHER] + [d for d, _ in PAUSED],
            "verbs": ["list", "watch"],
        },
        {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list", "watch"]},
    ]


def test_the_weekly_optimization_labels_then_holds_the_teacher_until_restore():
    docs = _render()
    spec = _one(docs, "CronWorkflow", "cogniverse-agent-optimization")["spec"][
        "workflowSpec"
    ]
    templates = _templates(spec)
    assert spec["onExit"] == "restore-serving"
    body = templates["optimize-all-agents"]
    assert "synchronization" not in body
    assert [[s["name"] for s in group] for group in body["steps"]] == [
        ["profile-ground-truth"],
        ["profile-labels"],
        ["train-agents"],
        ["restore-serving"],
        ["workflow"],
        ["restart-runtime"],
    ]
    labels = body["steps"][1][0]
    assert labels["when"] == "{{steps.profile-ground-truth.outputs.result}} == present"
    assert labels["templateRef"] == {"name": RUNNER, "template": "run-optimizer"}
    assert labels["arguments"]["parameters"] == [
        {"name": "mode", "value": "profile"},
        {"name": "tenant-id", "value": "{{workflow.parameters.tenant-id}}"},
        {"name": "lookback-hours", "value": "48"},
        {"name": "stage", "value": "labels"},
    ]
    assert body["steps"][3][0]["templateRef"] == {
        "name": RUNNER,
        "template": "restore-serving",
    }
    train = templates["train-agents"]
    assert train["synchronization"] == {"mutex": {"name": "optimization-teacher"}}
    assert [[s["name"] for s in group] for group in train["steps"]] == [
        ["make-room"],
        ["gateway-thresholds", "entity-extraction", "simba"],
        ["profile"],
    ]
    assert train["steps"][0][0]["templateRef"] == {
        "name": RUNNER,
        "template": "make-room-for-teacher",
    }
    assert train["steps"][2][0]["when"] == (
        "{{inputs.parameters.profile-ground-truth}} == present"
    )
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
    head = _one(docs, "Deployment", "cogniverse-vllm-llm-student")
    init = head["spec"]["template"]["spec"].get("initContainers") or []
    assert [c["name"] for c in init] == ["model-warm"]


def test_a_resident_teacher_runs_every_mode_directly_and_is_routed_to():
    docs = _render(
        "inference.vllm_llm_teacher.replicaCount=1",
        "inference.vllm_llm_teacher.trainingOnly=false",
        "argo.optimization.gpuRun.enabled=false",
    )
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)
    assert "onExit" not in spec
    assert templates["optimize"]["steps"] == [
        [LABEL_STEP],
        [
            {
                "name": "run-optimizer",
                "template": "run-optimizer",
                "arguments": {"parameters": WORKFLOW_ARGUMENTS},
            }
        ],
        [GOLDEN_STEP],
    ]
    assert {
        "teacher-run",
        "make-room-for-teacher",
        "restore-serving",
        "restore-recorded-pause",
        "check-serving-pause",
    } & set(templates) == set()
    assert [
        d["metadata"]["name"]
        for d in docs
        if d["kind"] == "CronWorkflow" and d["metadata"]["name"] == REAPER
    ] == []
    rules = _one(docs, "Role", "cogniverse-workflow-submitter")["rules"]
    assert [r for r in rules if "deployments/scale" in r["resources"]] == []
    assert [r for r in rules if "watch" in r["verbs"]] == []
    urls = json.loads(_runtime_env(docs)["INFERENCE_SERVICE_URLS"])
    assert urls["vllm_llm_teacher"] == "http://cogniverse-vllm-llm-teacher:8000"


def test_a_training_only_teacher_outside_the_cluster_is_called_by_training_alone():
    """Training reads the teacher's address from llm_config; the runtime reads
    where pro answers go from the service map, which leaves the teacher out."""
    external = ("inference.vllm_llm_teacher.externalUrl=http://teacher.example:28450",)
    answering = _render(*external, "inference.vllm_llm_teacher.trainingOnly=false")
    routed = json.loads(_runtime_env(answering)["INFERENCE_SERVICE_URLS"])
    resident = _templates(
        _one(
            _render("inference.vllm_llm_teacher.replicaCount=1"),
            "WorkflowTemplate",
            RUNNER,
        )["spec"]
    )
    docs = _render(*external)

    urls = json.loads(_runtime_env(docs)["INFERENCE_SERVICE_URLS"])
    assert routed["vllm_llm_teacher"] == "http://teacher.example:28450"
    assert urls == {k: v for k, v in routed.items() if k != "vllm_llm_teacher"}
    config = json.loads(
        _one(docs, "ConfigMap", "cogniverse-config")["data"]["config.json"]
    )
    assert config["llm_config"]["teacher"]["api_base"] == (
        "http://teacher.example:28450/v1"
    )
    assert [
        d["metadata"]["name"]
        for d in docs
        if d["kind"] == "Deployment" and d["metadata"]["name"] == TEACHER
    ] == []
    templates = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])
    assert templates["optimize"]["steps"] == resident["optimize"]["steps"]
    assert sorted(templates) == sorted(resident)


def _make_room_steps(servers, ingestor):
    return [
        [_pause_step("record-pause", "pause-serving")],
        [_scale(f"stop-{ingestor[0]}", ingestor[0], "0")],
        [_wait(f"gone-{ingestor[0]}", "wait-pods-gone", "selector", SELECTORS[-1])],
        [_scale(f"stop-{d}", d, "0") for d, _ in servers],
        [
            _wait(f"gone-{d}", "wait-pods-gone", "selector", selector)
            for (d, _), selector in zip(servers, SELECTORS[:-1])
        ],
    ]


def _restore_paused_steps(servers, ingestor):
    return [
        [_scale(f"start-{d}", d, replicas) for d, replicas in servers],
        [_wait(f"wait-{d}", "wait-ready", "deployment", d) for d, _ in servers],
        [_scale(f"start-{ingestor[0]}", ingestor[0], ingestor[1])],
        [_wait(f"wait-{ingestor[0]}", "wait-ready", "deployment", ingestor[0])],
        [_pause_step("clear-pause", "resume-serving")],
    ]


def test_the_gpu_modes_are_exactly_the_modes_that_train_the_router():
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    shipped = values["argo"]["optimization"]["gpuRun"]["modes"]
    reached = modes_reaching(CLI.read_text(), "FinetuningOrchestrator")
    assert sorted(shipped) == sorted(reached) == GPU_MODES


def test_a_gpu_mode_makes_room_trains_on_the_gpu_and_restores_under_the_mutex():
    docs = _render()
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)
    servers, ingestor = PAUSED[:-1], PAUSED[-1]

    assert templates["gpu-run"] == {
        "name": "gpu-run",
        "synchronization": {"mutex": {"name": "optimization-teacher"}},
        "steps": [
            [{"name": "trainer-image", "template": "trainer-image"}],
            [
                {
                    "name": "make-room",
                    "templateRef": {"name": RUNNER, "template": "make-room"},
                }
            ],
            [
                {
                    "name": "run-trainer",
                    "template": "run-trainer",
                    "arguments": {"parameters": WORKFLOW_ARGUMENTS},
                }
            ],
        ],
    }
    assert templates["trainer-image"] == {
        "name": "trainer-image",
        "activeDeadlineSeconds": 300,
        "container": {
            "image": TRAINER_IMAGE,
            "imagePullPolicy": "Never",
            "command": ["true"],
            "resources": {
                "requests": {"cpu": "50m", "memory": "64Mi"},
                "limits": {"cpu": "500m", "memory": "64Mi"},
            },
        },
    }
    assert templates["make-room"]["steps"] == _make_room_steps(servers, ingestor)
    assert templates["make-room-for-teacher"]["steps"] == _make_room_steps(
        servers, ingestor
    ) + [
        [_scale("start-teacher", TEACHER, "1")],
        [_wait("wait-teacher", "wait-ready", "deployment", TEACHER)],
    ]
    trainer = templates["run-trainer"]
    optimizer = templates["run-optimizer"]
    assert (trainer["inputs"], trainer["outputs"]) == (
        optimizer["inputs"],
        optimizer["outputs"],
    )
    assert trainer["securityContext"] == {"supplementalGroups": [992, 44]}
    container = trainer["container"]
    assert (
        container["image"],
        container["imagePullPolicy"],
        container["command"],
        container["args"],
    ) == (
        TRAINER_IMAGE,
        "Never",
        optimizer["container"]["command"],
        optimizer["container"]["args"],
    )
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "5813Mi"},
        "limits": {"cpu": "8", "memory": "5813Mi"},
    }
    env = {e["name"]: e for e in container["env"]}
    shared = {e["name"] for e in optimizer["container"]["env"]}
    assert set(env) - shared == {
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "MINIO_ENDPOINT",
        "MINIO_ACCESS_KEY",
        "MINIO_SECRET_KEY",
        "COGNIVERSE_ADAPTER_STORAGE_URI",
        "COGNIVERSE_ADAPTER_CACHE",
        "COGNIVERSE_OPEN_CORPUS_URI",
        "COGNIVERSE_TRAINER_DEVICE",
    }
    assert shared <= set(env)
    assert {
        name: env[name].get("value")
        for name in (
            "HF_HOME",
            "HF_HUB_OFFLINE",
            "MINIO_ENDPOINT",
            "COGNIVERSE_ADAPTER_STORAGE_URI",
            "COGNIVERSE_ADAPTER_CACHE",
            "COGNIVERSE_OPEN_CORPUS_URI",
            "COGNIVERSE_TRAINER_DEVICE",
        )
    } == {
        "HF_HOME": "/hf-cache",
        "HF_HUB_OFFLINE": "1",
        "MINIO_ENDPOINT": "http://cogniverse-minio:9000",
        "COGNIVERSE_ADAPTER_STORAGE_URI": "s3://cogniverse-adapters",
        "COGNIVERSE_ADAPTER_CACHE": "/adapter-cache",
        "COGNIVERSE_OPEN_CORPUS_URI": OPEN_CORPUS_URI,
        "COGNIVERSE_TRAINER_DEVICE": "cuda",
    }
    assert container["securityContext"] == {
        "privileged": True,
        "capabilities": {"add": ["SYS_PTRACE"]},
        "seccompProfile": {"type": "Unconfined"},
    }
    assert (
        env["MINIO_ACCESS_KEY"]["valueFrom"],
        env["MINIO_SECRET_KEY"]["valueFrom"],
    ) == (
        {"secretKeyRef": {"name": "cogniverse-minio", "key": "rootUser"}},
        {"secretKeyRef": {"name": "cogniverse-minio", "key": "rootPassword"}},
    )
    assert container["volumeMounts"] == [
        {
            "name": "config",
            "mountPath": "/app/configs/config.json",
            "subPath": "config.json",
            "readOnly": True,
        },
        {"name": "kfd", "mountPath": "/dev/kfd"},
        {"name": "dri", "mountPath": "/dev/dri"},
        {"name": "router-model-cache", "mountPath": "/hf-cache", "readOnly": True},
        {"name": "adapter-cache", "mountPath": "/adapter-cache"},
        {"name": "src-libs", "mountPath": "/app/libs"},
        {"name": "src-scripts", "mountPath": "/app/scripts"},
    ]
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert [
        volumes[n] for n in ("kfd", "dri", "router-model-cache", "adapter-cache")
    ] == [
        {"name": "kfd", "hostPath": {"path": "/dev/kfd"}},
        {"name": "dri", "hostPath": {"path": "/dev/dri"}},
        {
            "name": "router-model-cache",
            "hostPath": {"path": "/host-hf-cache", "type": "Directory"},
        },
        {"name": "adapter-cache", "emptyDir": {}},
    ]


def test_the_trainer_reads_the_router_services_own_model_cache():
    gliclass = _one(_render(), "Deployment", "cogniverse-gliclass")
    pod = gliclass["spec"]["template"]["spec"]
    (served,) = [v for v in pod["volumes"] if v["name"] == "model-cache"]
    runner = _one(_render(), "WorkflowTemplate", RUNNER)["spec"]
    (trained,) = [v for v in runner["volumes"] if v["name"] == "router-model-cache"]
    assert {k: v for k, v in trained.items() if k != "name"} == {
        k: v for k, v in served.items() if k != "name"
    }

    unshared = _render("hfCache.enabled=false", "hfCache.persistence.enabled=true")
    runner = _one(unshared, "WorkflowTemplate", RUNNER)["spec"]
    (trained,) = [v for v in runner["volumes"] if v["name"] == "router-model-cache"]
    assert trained == {
        "name": "router-model-cache",
        "persistentVolumeClaim": {"claimName": "cogniverse-gliclass-model-cache"},
    }


def test_a_resident_teacher_with_a_gpu_run_restores_without_the_teacher():
    docs = _render("inference.vllm_llm_teacher.replicaCount=1")
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)
    servers, ingestor = PAUSED[:-1], PAUSED[-1]

    assert spec["onExit"] == "restore-after-optimize"
    assert templates["optimize"]["steps"][1] == [
        {"name": "with-gpu", "when": MODE_IS_GPU, "template": "gpu-run"},
        {
            "name": "run-optimizer",
            "when": MODE_IS_GPU.replace("=~", "!~"),
            "template": "run-optimizer",
            "arguments": {"parameters": WORKFLOW_ARGUMENTS},
        },
    ]
    assert {"teacher-run", "make-room-for-teacher"} & set(templates) == set()
    assert templates["restore-serving"]["steps"] == _restore_paused_steps(
        servers, ingestor
    )
    rules = _one(docs, "Role", "cogniverse-workflow-submitter")["rules"]
    assert [
        r["resourceNames"] for r in rules if "deployments/scale" in r["resources"]
    ] == [[d for d, _ in PAUSED]]


def test_without_the_router_service_there_is_no_gpu_run():
    docs = _render("inference.gliclass.enabled=false")
    spec = _one(docs, "WorkflowTemplate", RUNNER)["spec"]
    templates = _templates(spec)

    assert {"gpu-run", "trainer-image", "make-room", "run-trainer"} & set(
        templates
    ) == set()
    assert [s["name"] for s in templates["optimize"]["steps"][1]] == [
        "with-teacher",
        "run-optimizer",
    ]
    assert templates["optimize"]["steps"][1][1]["when"] == (
        MODE_IS_TEACHER.replace("=~", "!~")
    )
    assert [
        d["metadata"]["name"]
        for d in docs
        if d["kind"] == "CronWorkflow"
        and d["metadata"]["name"].endswith("router-adapter")
    ] == []
    assert [
        d["metadata"]["name"]
        for d in docs
        if d["kind"] == "Job" and d["metadata"]["name"] == MIRROR_JOB
    ] == []


def test_the_open_corpus_is_mirrored_into_minio_after_its_bucket_on_every_deploy():
    docs = _render()
    job = _one(docs, "Job", MIRROR_JOB)
    bootstrap = _one(docs, "Job", "cogniverse-minio-bucket-bootstrap")
    annotations = job["metadata"]["annotations"]

    assert annotations == {
        "helm.sh/hook": "post-install,post-upgrade",
        "helm.sh/hook-weight": "10",
        "helm.sh/hook-delete-policy": "before-hook-creation",
    }
    assert int(annotations["helm.sh/hook-weight"]) > int(
        bootstrap["metadata"]["annotations"]["helm.sh/hook-weight"]
    )
    assert (
        job["spec"]["backoffLimit"],
        job["spec"]["ttlSecondsAfterFinished"],
        job["spec"]["template"]["spec"]["restartPolicy"],
    ) == (2, 3600, "OnFailure")
    (container,) = job["spec"]["template"]["spec"]["containers"]
    assert (
        container["image"],
        container["imagePullPolicy"],
        container["command"],
        container["resources"],
    ) == (
        TRAINER_IMAGE,
        "Never",
        [
            "python",
            "-m",
            "cogniverse_finetuning.dataset.open_router_corpus",
            "--to",
            OPEN_CORPUS_URI,
            "--cache-dir",
            "/tmp/open-router-corpus",
        ],
        {
            "requests": {"cpu": "500m", "memory": "1434Mi"},
            "limits": {"cpu": "2", "memory": "1434Mi"},
        },
    )
    assert container["env"] == [
        {"name": "HF_HOME", "value": "/tmp/hf-home"},
        {"name": "MINIO_ENDPOINT", "value": "http://cogniverse-minio:9000"},
        {
            "name": "MINIO_ACCESS_KEY",
            "valueFrom": {
                "secretKeyRef": {"name": "cogniverse-minio", "key": "rootUser"}
            },
        },
        {
            "name": "MINIO_SECRET_KEY",
            "valueFrom": {
                "secretKeyRef": {"name": "cogniverse-minio", "key": "rootPassword"}
            },
        },
    ]


def test_the_router_adapter_trains_weekly_for_the_quality_monitor_tenant():
    docs = _render("runtime.qualityMonitor.tenantId=acme:production")
    spec = _one(docs, "CronWorkflow", "cogniverse-router-adapter")["spec"]
    assert spec == {
        "schedule": "0 2 * * 6",
        "timezone": "UTC",
        "concurrencyPolicy": "Forbid",
        "successfulJobsHistoryLimit": 5,
        "failedJobsHistoryLimit": 3,
        "workflowSpec": {
            "workflowTemplateRef": {"name": RUNNER},
            "arguments": {
                "parameters": [
                    {"name": "mode", "value": "router-adapter"},
                    {"name": "tenant-id", "value": "acme:production"},
                ]
            },
        },
    }


def test_the_adapter_bucket_is_created_with_the_ingestion_bucket():
    job = _one(_render(), "Job", "cogniverse-minio-bucket-bootstrap")
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    assert [line.strip() for line in script.splitlines() if "mc mb" in line] == [
        'mc mb --ignore-existing "minio/cogniverse-ingest"',
        'mc mb --ignore-existing "minio/cogniverse-adapters"',
    ]


def test_a_gpu_run_without_minio_is_refused():
    args = ["helm", "template", "cogniverse", str(CHART)]
    for name in ROCM:
        args += ["-f", str(CHART / name)]
    args += ["--set", "minio.enabled=false"]

    out = subprocess.run(args, capture_output=True, text=True, check=False)

    assert out.returncode == 1
    assert (
        "argo.optimization.gpuRun publishes trained adapters to MinIO; enable minio"
        in out.stderr
    )


def test_a_recorded_pause_is_restored_every_ten_minutes_under_the_teacher_mutex():
    docs = _render()
    reaper = _one(docs, "CronWorkflow", REAPER)["spec"]
    templates = _templates(_one(docs, "WorkflowTemplate", RUNNER)["spec"])

    assert {key: reaper[key] for key in reaper if key != "workflowSpec"} == {
        "schedule": "*/10 * * * *",
        "timezone": "UTC",
        "concurrencyPolicy": "Forbid",
        "successfulJobsHistoryLimit": 1,
        "failedJobsHistoryLimit": 3,
    }
    assert reaper["workflowSpec"]["entrypoint"] == "reap"
    assert reaper["workflowSpec"]["volumes"] == [
        {"name": "config", "configMap": {"name": "cogniverse-config"}},
        {
            "name": "src-libs",
            "hostPath": {"path": "/cogniverse-src/libs", "type": "Directory"},
        },
        {
            "name": "src-scripts",
            "hostPath": {"path": "/cogniverse-src/scripts", "type": "Directory"},
        },
    ]
    assert reaper["workflowSpec"]["templates"] == [
        {
            "name": "reap",
            "steps": [
                [
                    {
                        "name": "restore-recorded-pause",
                        "templateRef": {
                            "name": RUNNER,
                            "template": "restore-recorded-pause",
                        },
                    }
                ]
            ],
        }
    ]
    assert templates["restore-recorded-pause"]["steps"] == [
        [{"name": "check", "template": "check-serving-pause"}],
        [
            {
                "name": "restore-serving",
                "when": "{{steps.check.outputs.result}} == paused",
                "template": "restore-serving",
            }
        ],
    ]
    assert templates["restore-serving"]["synchronization"] == {
        "mutex": {"name": "optimization-teacher"}
    }
    # Half the ten-minute schedule: a check whose pod cannot start frees the
    # next slot, and the restore's wait for the mutex is not cut.
    assert templates["check-serving-pause"]["activeDeadlineSeconds"] == 300
    assert "activeDeadlineSeconds" not in templates["restore-serving"]
    check = templates["check-serving-pause"]["container"]
    assert (check["command"], check["args"]) == (
        ["python", "-m", "cogniverse_runtime.optimization_cli"],
        ["--mode", "serving-pause-check"],
    )
    assert [e["name"] for e in check["env"]] == [
        "BACKEND_URL",
        "BACKEND_PORT",
        "TELEMETRY_HTTP_ENDPOINT",
        "TELEMETRY_OTLP_ENDPOINT",
        "INFERENCE_SERVICE_URLS",
        "COGNIVERSE_INFERENCE_API_KEY",
    ]
