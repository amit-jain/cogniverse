"""A router-adapter run on the e2e cluster, started both ways one starts: the
weekly ``router-adapter`` CronWorkflow and the operator's optimize route.

The run stops the paused services under the teacher mutex, trains the tenant's
GLiClass router adapter on the GPU from the reviewed routing decisions in its
default project, publishes it to MinIO, registers it, records the promotion on
its experiment span and restores serving. The gliclass sidecar then serves the
published adapter: its holdout accuracy is the one the run measured.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from cogniverse_core.adapters import AdapterRegistry
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    ROUTER_QUERY_PREFIX,
    ROUTER_SOURCES,
    STEPS_CRITERIA,
    STEPS_INSTRUCTION,
    WANTS_CRITERIA,
    WANTS_INSTRUCTION,
)
from cogniverse_core.query.serving_pause import current_serving_pause
from cogniverse_finetuning.dataset.open_router_corpus import (
    PHRASES,
    WRITTEN,
    load_open_router_corpus,
    mirror_uri,
    read_open_router_manifest,
)
from cogniverse_finetuning.dataset.router_dataset import (
    group_split,
    read_router_gate,
    read_steps_gate,
    read_wants_gate,
    routed_examples,
    router_training_split,
)
from cogniverse_finetuning.dataset.router_steps import (
    STEPS_WRITTEN_KINDS,
    load_written_steps,
    steps_examples,
)
from cogniverse_finetuning.dataset.router_wants import (
    WANTS_WRITTEN_KINDS,
    load_written_wants,
    wants_examples,
)
from cogniverse_finetuning.evaluation.promotion import (
    STEPS_GATE_MIN_RIGHT,
    WANTS_GATE_MIN_RIGHT,
    check_label_gate,
    check_router_gate,
)
from cogniverse_finetuning.orchestrator import OrchestrationConfig
from cogniverse_finetuning.training.classifier_trainer import (
    RouterLabels,
    holdout_label_sets,
)
from cogniverse_foundation.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    canonical_tenant_id,
)
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.optimization_options import ROUTER_ADAPTER_MODE
from cogniverse_vespa.config.config_store import VespaConfigStore
from cogniverse_vespa.registry.adapter_store import VespaAdapterStore
from tests.e2e import query_path_corpus
from tests.e2e.cluster import KUBECTL_CONTEXT, RUNTIME
from tests.e2e.tenants import unique_id
from tests.e2e.test_cronworkflow_execution_e2e import (
    _delete_workflow,
    _failed_step_logs,
    _require_cronworkflow,
    _submit_workflow_from_cron,
    _wait_for_workflow_terminal,
    _workflow_pod_logs,
)
from tests.finetuning.integration.router_real import seed_routing_reviews
from tests.utils.shipped_agents import (
    SHIPPED_RETRIEVAL_AGENT,
    SHIPPED_SOURCE_OF_AGENT,
)
from tests.utils.teacher_lease import (
    RUNNER_TEMPLATE,
    Kubectl,
    serving_replicas,
    teacher_run_plan,
)

# The run stops serving under the teacher mutex, so it runs before the session
# leases the teacher and only when teacher runs are selected.
pytestmark = [
    pytest.mark.requires_teacher_model(owns_lease=True),
    pytest.mark.needs_shipped_settings("the in-cluster teacher"),
]

NAMESPACE = "cogniverse"
CRON = "cogniverse-router-adapter"
TRAINING_STEP = "run-trainer"
ADAPTER_BUCKET = "cogniverse-adapters"
OPEN_CORPUS_ROOT = f"s3://{ADAPTER_BUCKET}/open-router-corpus"
ADAPTER_FILES = [
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "router_labels.json",
]
PHOENIX = {
    "grpc_endpoint": "localhost:33317",
    "http_endpoint": "http://localhost:33006",
}
VESPA = {"backend_url": "http://localhost", "backend_port": 33080}
# Measured: about 8.5 minutes for a tenant run, 12.5 for a scheduled one that
# also generated examples, 25.8 for a __system__ run on the GPU (19.7 of them
# training 2991 open examples). Restoring serving may wait up to
# teacherRun.readyTimeout (30m) for the paused vLLM encoders, so the budget is
# that plus the rest.
WORKFLOW_TIMEOUT_S = 3600.0
# Reviewed decisions per source: 64 in all, above min_router_examples (50), so
# the run trains on them alone and generates nothing.
PER_INDEX = 16
_OPEN_ROWS = json.loads(PHRASES.read_text()) + json.loads(WRITTEN.read_text())
# The sources the tenant run's tenant holds: the ones the committed open
# corpus phrases and written queries are labelled with, in router order.
TENANT_SOURCES = tuple(
    s for s in ROUTER_SOURCES if s in {row["label"] for row in _OPEN_ROWS}
)
LABELS = RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA))
CONFIG = json.loads(query_path_corpus.CONFIG_PATH.read_text())


def _decisions() -> list[tuple[str, str, str]]:
    """``(query, chosen_agent, modality)``: the first ``PER_INDEX`` open-corpus
    queries of each tenant source, routed to that source's agent."""
    agent_of = SHIPPED_RETRIEVAL_AGENT
    decisions = []
    for source in TENANT_SOURCES:
        queries = [row["query"] for row in _OPEN_ROWS if row["label"] == source]
        decisions += [(q, agent_of[source], source) for q in queries[:PER_INDEX]]
    return decisions


@pytest.fixture
def cluster_telemetry():
    """A telemetry manager on the cluster's Phoenix, as the runtime's is."""
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    manager = TelemetryManager(
        TelemetryConfig(
            otlp_endpoint=PHOENIX["grpc_endpoint"],
            provider_config=dict(PHOENIX),
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    yield manager
    manager.shutdown()
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


@pytest.fixture
def registry() -> AdapterRegistry:
    return AdapterRegistry(store=VespaAdapterStore(**VESPA))


def _runtime_python(script: str, *args: object, timeout: int = 300) -> dict:
    """Run ``script`` in the runtime pod with JSON ``args`` as ``sys.argv[1]``;
    its last stdout line, parsed."""
    result = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            NAMESPACE,
            "exec",
            "deploy/cogniverse-runtime",
            "-c",
            "runtime",
            "--",
            "python3",
            "-c",
            script,
            json.dumps(args),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"runtime pod python failed: rc={result.returncode}\n"
        f"stdout={result.stdout[-2000:]!r}\nstderr={result.stderr[-2000:]!r}"
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


_MINIO = """
import json, os, sys
import boto3
bucket, prefix, delete = json.loads(sys.argv[1])
s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["MINIO_ENDPOINT"],
    aws_access_key_id=os.environ["MINIO_ACCESS_KEY"],
    aws_secret_access_key=os.environ["MINIO_SECRET_KEY"],
)
keys = sorted(
    obj["Key"]
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    for obj in page.get("Contents", []) or []
)
for key in keys if delete else []:
    s3.delete_object(Bucket=bucket, Key=key)
print(json.dumps(keys))
"""

# The gliclass service the runtime's gateway routes with, called through the
# runtime's own client, once per group of queries sharing a label set.
_CLASSIFY_SETS = """
import json, os, sys
from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_foundation.config.inference_service import parse_inference_service_urls
model, instruction, groups, adapter = json.loads(sys.argv[1])
url = parse_inference_service_urls(os.environ["INFERENCE_SERVICE_URLS"])["gliclass"]
client = RemoteGliclassClient(url, model)
adapter = tuple(adapter) if adapter else None
print(json.dumps([client.classify(queries, instruction, labels, adapter) for queries, labels in groups]))
"""


def _served(
    model: str,
    queries: list[str],
    label_sets: list[tuple[str, ...]],
    adapter: list[str] | None,
    labels: RouterLabels | None = None,
) -> list[dict[str, float]]:
    """Per query, the gliclass service's probabilities over its own label
    set of ``labels`` (the source labels when None), as the run scored it."""
    labels = labels or LABELS
    groups: dict[tuple[str, ...], list[int]] = {}
    for position, label_set in enumerate(label_sets):
        groups.setdefault(label_set, []).append(position)
    answered = _runtime_python(
        _CLASSIFY_SETS,
        model,
        labels.instruction,
        [
            [[queries[i] for i in positions], dict(labels.subset(label_set).criteria)]
            for label_set, positions in groups.items()
        ],
        adapter,
        timeout=900,
    )
    predictions: list[dict[str, float]] = [{} for _ in queries]
    for positions, scored in zip(groups.values(), answered):
        for position, prediction in zip(positions, scored):
            predictions[position] = prediction
    return predictions


def _gliclass_restarts(kubectl: Kubectl) -> int:
    """Container restarts of the gliclass pods: serving a holdout must not
    restart (OOM-kill) the router service the gateway depends on."""
    pods = kubectl.json(
        "get", "pods", "-l", "app.kubernetes.io/component=inference-gliclass"
    )["items"]
    return sum(
        status["restartCount"]
        for pod in pods
        for status in pod["status"]["containerStatuses"]
    )


def _accuracy(predictions: list[dict[str, float]], labels: list[str]) -> float:
    return sum(
        max(p, key=p.get) == label for p, label in zip(predictions, labels)
    ) / len(labels)


def _training_outcome(workflow: str, status: dict) -> dict:
    (node,) = [
        n
        for n in status["nodes"].values()
        if n.get("type") == "Pod" and n.get("displayName") == TRAINING_STEP
    ]
    (outcome,) = [
        p["value"]
        for p in node.get("outputs", {}).get("parameters", [])
        if p["name"] == "outcome"
    ]
    assert outcome, f"{workflow} {TRAINING_STEP} wrote no outcome"
    return json.loads(outcome)


def _experiment_span(provider, project: str, run_id: str) -> dict:
    """The attributes of the router run's experiment span ``run_id``."""

    async def read():
        deadline = time.monotonic() + 120
        while True:
            end = datetime.now(timezone.utc)
            spans = await provider.traces.get_all_spans(
                project=project,
                start_time=end - timedelta(hours=3),
                end_time=end,
                filters={"name": "experiment.gateway_router.classifier_lora"},
            )
            if not spans.empty:
                rows = spans[spans["attributes.experiment.run_id"] == run_id]
                if len(rows) == 1:
                    return rows.iloc[0]
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"no single experiment span with run id {run_id} in {project}: "
                    f"{len(spans)} experiment spans"
                )
            await asyncio.sleep(5)

    row = asyncio.run(read())
    return {
        key.removeprefix("attributes."): value
        for key, value in row.items()
        if key.startswith("attributes.promotion.")
        or key == "attributes.experiment.run_id"
    }


def _from_the_weekly_schedule(tenant_id: str) -> str:
    _require_cronworkflow(CRON)
    return _submit_workflow_from_cron(CRON, parameters={"tenant-id": tenant_id})


def _through_the_operator_route(tenant_id: str, options: dict | None = None) -> str:
    response = httpx.post(
        f"{RUNTIME}/admin/tenant/{tenant_id}/optimize",
        json={"mode": ROUTER_ADAPTER_MODE, **({"options": options} if options else {})},
        timeout=60,
    )
    assert response.status_code == 200, response.text
    assert response.json()["mode"] == ROUTER_ADAPTER_MODE
    return response.json()["workflow_name"]


def test_an_operator_run_trains_the_system_adapter_from_the_corpus_mirror(registry):
    """The deploy's mirror Job put every query source's pinned file in MinIO;
    an operator run for ``__system__`` trains the shared adapter from it on
    the cluster, whose pods cannot reach the Hub, and the gliclass sidecar
    serves the result at the accuracy the run measured."""
    kubectl = Kubectl()
    paused = teacher_run_plan(
        kubectl.json("get", "workflowtemplate", RUNNER_TEMPLATE)
    ).paused
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_router")
    query_sources = [s for s in read_open_router_manifest() if s.text_field]
    # The same pinned bytes the cluster reads, from the host's Hub cache.
    opened = load_open_router_corpus(None, "outputs/open_router_corpus")

    assert _runtime_python(_MINIO, ADAPTER_BUCKET, "open-router-corpus/", False) == (
        sorted(
            mirror_uri(OPEN_CORPUS_ROOT, s).removeprefix(f"s3://{ADAPTER_BUCKET}/")
            for s in query_sources
        )
    )

    workflow = _through_the_operator_route(SYSTEM_TENANT_ID)
    row = None
    try:
        try:
            status = _wait_for_workflow_terminal(workflow, timeout_s=WORKFLOW_TIMEOUT_S)
            if status.get("phase") != "Succeeded":
                pytest.fail(
                    f"{workflow} phase={status.get('phase')!r} "
                    f"message={status.get('message')!r}\n"
                    f"{_failed_step_logs(workflow, status)}\n"
                    f"{_workflow_pod_logs(workflow)[-4000:]}"
                )
            outcome = _training_outcome(workflow, status)
        finally:
            _delete_workflow(workflow)

        row = registry.get_adapter(outcome["adapter_id"])
        assert outcome == {
            "status": outcome["promotion"]["decision"],
            "tenant_id": SYSTEM_TENANT_ID,
            "adapter_id": row.adapter_id,
            "adapter_uri": row.adapter_uri,
            "shared_adapter_id": None,
            "promotion": row.metrics["promotion"],
            "router_gate": row.metrics["router_gate"],
            "counts": {"real": 0, "annotated": 0, "generated": 0, "open": len(opened)},
            "router_thresholds": row.metrics["router_thresholds"],
        }
        assert (
            row.tenant_id,
            row.agent_type,
            row.model_type,
            row.status,
            row.metrics["router_sources"],
        ) == (
            SYSTEM_TENANT_ID,
            "gateway_router",
            "classifier",
            "active" if outcome["status"] == "promote" else "inactive",
            None,
        )
        assert row.metrics["device"] == "cuda"

        defaults = OrchestrationConfig(
            tenant_id=SYSTEM_TENANT_ID,
            project="experiments",
            model_type="classifier",
            agent_type="gateway_router",
        )
        _, _, holdout = router_training_split(
            [],
            [],
            opened,
            defaults.router_holdout_fraction,
            defaults.router_validation_fraction,
            defaults.seed,
        )
        queries = [f"{ROUTER_QUERY_PREFIX}{e.query}" for e in holdout]
        labels = [e.label for e in holdout]
        label_sets = holdout_label_sets(holdout, LABELS, None, defaults.seed + 2)
        model = get_inference_service_spec("gliclass").model_id
        assert set(row.metrics["holdout_accuracy_by_source"]) == set(labels)

        def served(adapter):
            return _served(model, queries, label_sets, adapter)

        restarts = _gliclass_restarts(kubectl)
        assert (
            _accuracy(served([row.adapter_id, row.adapter_uri]), labels),
            _accuracy(served(None), labels),
            _gliclass_restarts(kubectl),
        ) == (
            outcome["promotion"]["candidate_accuracy"],
            outcome["promotion"]["base_accuracy"],
            restarts,
        )
        gate = read_router_gate()
        gate_queries = [f"{ROUTER_QUERY_PREFIX}{q.query}" for q in gate]
        gate_sets = [tuple(LABELS.criteria)] * len(gate)

        def gate_right(adapter):
            return [
                max(p, key=p.get) == q.source
                for p, q in zip(_served(model, gate_queries, gate_sets, adapter), gate)
            ]

        assert row.metrics["router_gate"] == asdict(
            check_router_gate(
                [q.source for q in gate],
                gate_right([row.adapter_id, row.adapter_uri]),
                gate_right(
                    [previous.adapter_id, previous.adapter_uri] if previous else None
                ),
                "active" if previous else "base",
            )
        )
        assert (
            outcome["promotion"]["gate_passed"] == row.metrics["router_gate"]["passed"]
        )
        assert serving_replicas(kubectl, paused) == {
            step.deployment: (step.replicas, step.replicas) for step in paused
        }
        assert current_serving_pause(VespaConfigStore(**VESPA)) is None
    finally:
        if row is not None:
            registry.delete_adapter(row.adapter_id)
            _runtime_python(
                _MINIO,
                ADAPTER_BUCKET,
                row.adapter_uri.removeprefix(f"s3://{ADAPTER_BUCKET}/") + "/",
                True,
            )
        if previous is not None:
            registry.activate_adapter(previous.adapter_id)


@pytest.mark.parametrize("question", ["steps", "wants"])
def test_an_operator_run_trains_the_question_adapter_the_router_serves(
    registry, question
):
    """An operator run for ``__system__`` with ``question: steps`` or
    ``question: wants`` trains that adapter on the cluster from the recorded
    requests and the corpus mirror. The served model learns the question: the
    adapter passes the gate and is promoted, and the gliclass sidecar answers
    the holdout and the gate questions with it as the run scored them."""
    kubectl = Kubectl()
    paused = teacher_run_plan(
        kubectl.json("get", "workflowtemplate", RUNNER_TEMPLATE)
    ).paused
    agent_type = f"gateway_{question}"
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, agent_type)
    defaults = OrchestrationConfig(
        tenant_id=SYSTEM_TENANT_ID,
        project="experiments",
        model_type="classifier",
        agent_type=agent_type,
    )
    # The same pinned bytes the cluster reads, from the host's Hub cache.
    opened = load_open_router_corpus(None, "outputs/open_router_corpus")
    if question == "steps":
        labels = RouterLabels(
            instruction=STEPS_INSTRUCTION, criteria=dict(STEPS_CRITERIA)
        )
        examples = steps_examples(load_written_steps(), opened, defaults.seed)
        kinds = tuple(STEPS_WRITTEN_KINDS)
        gate = [(q.query, q.steps) for q in read_steps_gate()]
        min_right = STEPS_GATE_MIN_RIGHT
    else:
        labels = RouterLabels(
            instruction=WANTS_INSTRUCTION, criteria=dict(WANTS_CRITERIA)
        )
        examples = wants_examples(
            load_written_wants(),
            load_written_steps(),
            opened,
            defaults.wants_several_steps,
            defaults.wants_open_questions,
            defaults.seed,
        )
        kinds = (*STEPS_WRITTEN_KINDS, *WANTS_WRITTEN_KINDS)
        gate = [(q.query, q.wants) for q in read_wants_gate()]
        min_right = WANTS_GATE_MIN_RIGHT
    written = Counter(e.origin.split(":")[0] for e in examples)
    counts = {kind: written[kind] for kind in sorted(kinds) if written[kind]}
    counts["open"] = len(examples) - sum(counts.values())
    _, holdout = group_split(examples, defaults.router_holdout_fraction, defaults.seed)

    row = None
    try:
        # The run is judged against the base model alone.
        if previous is not None:
            registry.deactivate_adapter(previous.adapter_id)
        workflow = _through_the_operator_route(SYSTEM_TENANT_ID, {"question": question})
        try:
            status = _wait_for_workflow_terminal(workflow, timeout_s=WORKFLOW_TIMEOUT_S)
            if status.get("phase") != "Succeeded":
                pytest.fail(
                    f"{workflow} phase={status.get('phase')!r} "
                    f"message={status.get('message')!r}\n"
                    f"{_failed_step_logs(workflow, status)}\n"
                    f"{_workflow_pod_logs(workflow)[-4000:]}"
                )
            outcome = _training_outcome(workflow, status)
        finally:
            _delete_workflow(workflow)

        row = registry.get_adapter(outcome["adapter_id"])
        assert outcome["promotion"]["active_accuracy"] is None
        assert outcome == {
            "status": "promote",
            "tenant_id": SYSTEM_TENANT_ID,
            "adapter_id": row.adapter_id,
            "adapter_uri": row.adapter_uri,
            "promotion": row.metrics["promotion"],
            "counts": counts,
            f"{question}_gate": row.metrics[f"{question}_gate"],
        }
        assert (
            outcome["promotion"]["decision"],
            outcome["promotion"]["gate_passed"],
            row.metrics[f"{question}_gate"]["passed"],
        ) == ("promote", True, True)
        run_name = row.adapter_uri.removeprefix(
            f"s3://{ADAPTER_BUCKET}/{SYSTEM_TENANT_ID}/"
        )
        assert re.fullmatch(
            rf"classifier_{agent_type}_\d{{8}}_\d{{6}}_\d{{6}}", run_name
        ), row.adapter_uri
        assert (
            row.tenant_id,
            row.agent_type,
            row.model_type,
            row.status,
            row.metrics["device"],
            row.metrics["holdout_examples"],
        ) == (
            SYSTEM_TENANT_ID,
            agent_type,
            "classifier",
            "active",
            "cuda",
            len(holdout),
        )

        model = get_inference_service_spec("gliclass").model_id
        both = [tuple(labels.criteria)]

        def served(queries, adapter):
            return _served(
                model,
                [f"{ROUTER_QUERY_PREFIX}{query}" for query in queries],
                both * len(queries),
                adapter,
                labels,
            )

        candidate = [row.adapter_id, row.adapter_uri]
        holdout_queries = [e.query for e in holdout]
        holdout_labels = [e.label for e in holdout]
        assert (
            _accuracy(served(holdout_queries, candidate), holdout_labels),
            _accuracy(served(holdout_queries, None), holdout_labels),
        ) == (
            outcome["promotion"]["candidate_accuracy"],
            outcome["promotion"]["base_accuracy"],
        )
        answers = served([query for query, _ in gate], candidate)
        assert row.metrics[f"{question}_gate"] == asdict(
            check_label_gate(
                [label for _, label in gate],
                [max(p, key=p.get) == label for p, (_, label) in zip(answers, gate)],
                min_right,
            )
        )
        assert serving_replicas(kubectl, paused) == {
            step.deployment: (step.replicas, step.replicas) for step in paused
        }
        assert current_serving_pause(VespaConfigStore(**VESPA)) is None
    finally:
        if row is not None:
            registry.delete_adapter(row.adapter_id)
            _runtime_python(
                _MINIO,
                ADAPTER_BUCKET,
                row.adapter_uri.removeprefix(f"s3://{ADAPTER_BUCKET}/") + "/",
                True,
            )
        if previous is not None:
            registry.activate_adapter(previous.adapter_id)


@pytest.mark.parametrize(
    "submit",
    [_from_the_weekly_schedule, _through_the_operator_route],
    ids=["weekly-schedule", "operator-route"],
)
def test_a_run_trains_publishes_and_serves_a_tenant_router_adapter(
    cluster_telemetry, registry, submit
):
    kubectl = Kubectl()
    paused = teacher_run_plan(
        kubectl.json("get", "workflowtemplate", RUNNER_TEMPLATE)
    ).paused
    shared = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_router")
    tenant_id = canonical_tenant_id(unique_id("e2e_router"))
    with httpx.Client(base_url=RUNTIME) as client:
        query_path_corpus.ensure_tenant(
            client,
            tenant_id,
            query_path_corpus.tenant_base_schemas(CONFIG, TENANT_SOURCES),
        )
    decisions = _decisions()
    _, project, provider = asyncio.run(
        seed_routing_reviews(cluster_telemetry, PHOENIX, tenant_id, decisions)
    )
    assert project == f"cogniverse-{tenant_id}"

    try:
        workflow = submit(tenant_id)
        try:
            status = _wait_for_workflow_terminal(workflow, timeout_s=WORKFLOW_TIMEOUT_S)
            if status.get("phase") != "Succeeded":
                pytest.fail(
                    f"{workflow} phase={status.get('phase')!r} "
                    f"message={status.get('message')!r}\n"
                    f"{_failed_step_logs(workflow, status)}\n"
                    f"{_workflow_pod_logs(workflow)[-4000:]}"
                )
            outcome = _training_outcome(workflow, status)
        finally:
            _delete_workflow(workflow)

        row = registry.get_adapter(outcome["adapter_id"])
        run_name = row.adapter_uri.removeprefix(f"s3://{ADAPTER_BUCKET}/{tenant_id}/")
        assert re.fullmatch(r"classifier_gateway_router_\d{8}_\d{6}_\d{6}", run_name), (
            row.adapter_uri
        )
        assert outcome == {
            "status": outcome["promotion"]["decision"],
            "tenant_id": tenant_id,
            "adapter_id": row.adapter_id,
            "adapter_uri": row.adapter_uri,
            "shared_adapter_id": shared.adapter_id if shared else None,
            "promotion": row.metrics["promotion"],
            "router_gate": None,
            "counts": {
                "real": 0,
                "annotated": len(decisions),
                "generated": 0,
                "open": 0,
            },
            "router_thresholds": row.metrics["router_thresholds"],
        }
        assert (
            row.tenant_id,
            row.agent_type,
            row.model_type,
            row.status,
            row.metrics["router_sources"],
        ) == (
            tenant_id,
            "gateway_router",
            "classifier",
            "active" if outcome["status"] == "promote" else "inactive",
            list(TENANT_SOURCES),
        )
        assert row.metrics["device"] == "cuda"

        span = _experiment_span(
            cluster_telemetry.get_provider(
                tenant_id=tenant_id, project_name="experiments"
            ),
            cluster_telemetry.config.get_project_name(tenant_id, "experiments"),
            row.experiment_run_id,
        )
        assert span == {
            "experiment.run_id": row.experiment_run_id,
            **{
                f"promotion.{field}": value
                for field, value in outcome["promotion"].items()
                if value is not None
            },
        }

        assert _runtime_python(_MINIO, ADAPTER_BUCKET, f"{tenant_id}/", False) == [
            f"{tenant_id}/{run_name}/{name}" for name in ADAPTER_FILES
        ]

        defaults = OrchestrationConfig(
            tenant_id=tenant_id,
            project=project,
            model_type="classifier",
            agent_type="gateway_router",
        )
        reviewed = asyncio.run(
            routed_examples(provider, project, TENANT_SOURCES, SHIPPED_SOURCE_OF_AGENT)
        )
        _, _, holdout = router_training_split(
            reviewed,
            [],
            [],
            defaults.router_holdout_fraction,
            defaults.router_validation_fraction,
            defaults.seed,
        )
        # The text the gateway sends the service for a query.
        queries = [f"{ROUTER_QUERY_PREFIX}{e.query}" for e in holdout]
        labels = [e.label for e in holdout]
        label_sets = holdout_label_sets(
            holdout, LABELS, list(TENANT_SOURCES), defaults.seed + 2
        )
        model = get_inference_service_spec("gliclass").model_id

        def served(adapter):
            return _served(model, queries, label_sets, adapter)

        base = [shared.adapter_id, shared.adapter_uri] if shared else None
        restarts = _gliclass_restarts(kubectl)
        assert (
            _accuracy(served([row.adapter_id, row.adapter_uri]), labels),
            _accuracy(served(base), labels),
            _gliclass_restarts(kubectl),
        ) == (
            outcome["promotion"]["candidate_accuracy"],
            outcome["promotion"]["base_accuracy"],
            restarts,
        )

        assert serving_replicas(kubectl, paused) == {
            step.deployment: (step.replicas, step.replicas) for step in paused
        }
        assert current_serving_pause(VespaConfigStore(**VESPA)) is None
    finally:
        for adapter in registry.list_adapters(tenant_id, agent_type="gateway_router"):
            registry.delete_adapter(adapter.adapter_id)
        _runtime_python(_MINIO, ADAPTER_BUCKET, f"{tenant_id}/", True)
        httpx.delete(f"{RUNTIME}/admin/tenants/{tenant_id}", timeout=300)
