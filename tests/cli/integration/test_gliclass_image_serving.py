"""The served GLiClass router scores as the router trainer does, with and
without a tenant's adapter.

The cluster's gliclass pod runs the image built from
``deploy/gliclass/Dockerfile``. The references are
``ClassifierFinetuner.predict`` outputs recorded by
``scripts/record_model_references.py gliclass``, beside the small adapter they
were recorded with. The adapter reaches the pod by ``kubectl cp`` (a
``file://`` URI) and through the cluster's MinIO (an ``s3://`` URI, uploaded
from inside the pod with the object-store keys the chart gives it).
"""

from __future__ import annotations

import json
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from tests.utils.vllm_sidecar import E2E_CONTEXT

pytestmark = [pytest.mark.integration, pytest.mark.local_only]

NAMESPACE = "cogniverse"
POD_SELECTOR = "app.kubernetes.io/component=inference-gliclass"
REPO_ROOT = Path(__file__).resolve().parents[3]
REFERENCE = json.loads(
    (REPO_ROOT / "tests/fixtures/model_references/gliclass.json").read_text()
)
ADAPTER_DIR = REPO_ROOT / REFERENCE["adapter_dir"]
POD_ADAPTER_DIR = "/tmp/test-adapters/reference"
TOLERANCE = 1e-4


def _kubectl(*args: str) -> str:
    result = subprocess.run(
        ["kubectl", "--context", E2E_CONTEXT, "-n", NAMESPACE, *args],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {result.stderr}")
    return result.stdout


def _classify(url: str, *adapters: dict | None) -> httpx.Response:
    """Ask the reference question once per adapter (the base model for None;
    once of the base model when none is given) in one request."""
    return httpx.post(
        f"{url}/classify",
        json={
            "queries": REFERENCE["texts"],
            "questions": [
                {
                    "instruction": REFERENCE["instruction"],
                    "labels": REFERENCE["labels"],
                    "adapter": adapter,
                }
                for adapter in adapters or (None,)
            ],
        },
        timeout=120,
    )


def _answer(response: httpx.Response) -> dict:
    (answer,) = response.json()["answers"]
    return answer


def _assert_scores(predictions: list[dict], reference: list[dict]) -> None:
    assert [list(p) for p in predictions] == [list(r) for r in reference]
    assert [max(p, key=p.get) for p in predictions] == [
        max(r, key=r.get) for r in reference
    ]
    worst = max(
        abs(p[label] - r[label]) for p, r in zip(predictions, reference) for label in r
    )
    assert worst <= TOLERANCE, worst


@pytest.fixture(scope="module")
def served(remote_inference):
    return remote_inference.resolve("gliclass").base_url


@pytest.fixture(scope="module")
def gliclass_pod(served) -> str:
    pods = json.loads(_kubectl("get", "pods", "-l", POD_SELECTOR, "-o", "json"))
    running = [
        p["metadata"]["name"]
        for p in pods["items"]
        if p["status"].get("phase") == "Running"
    ]
    assert len(running) == 1, running
    return running[0]


@pytest.fixture(scope="module")
def adapter_in_pod(gliclass_pod) -> str:
    _kubectl("exec", gliclass_pod, "--", "mkdir", "-p", POD_ADAPTER_DIR)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        _kubectl(
            "cp", str(ADAPTER_DIR / name), f"{gliclass_pod}:{POD_ADAPTER_DIR}/{name}"
        )
    yield f"file://{POD_ADAPTER_DIR}"
    _kubectl("exec", gliclass_pod, "--", "rm", "-rf", POD_ADAPTER_DIR)


UPLOAD = """
import os, sys, boto3
from botocore.config import Config
client = boto3.client("s3", endpoint_url=os.environ["MINIO_ENDPOINT"],
    aws_access_key_id=os.environ["MINIO_ACCESS_KEY"],
    aws_secret_access_key=os.environ["MINIO_SECRET_KEY"],
    region_name="us-east-1", config=Config(signature_version="s3v4"))
bucket, prefix, source, action = sys.argv[1:5]
if action == "put":
    if bucket not in [b["Name"] for b in client.list_buckets()["Buckets"]]:
        client.create_bucket(Bucket=bucket)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        client.upload_file(f"{source}/{name}", bucket, f"{prefix}/{name}")
else:
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        client.delete_object(Bucket=bucket, Key=f"{prefix}/{name}")
"""


@pytest.fixture(scope="module")
def adapter_in_minio(gliclass_pod, adapter_in_pod) -> str:
    prefix = f"test-adapters/{uuid.uuid4().hex}"
    args = ("router-adapters", prefix, POD_ADAPTER_DIR)
    _kubectl("exec", gliclass_pod, "--", "python", "-c", UPLOAD, *args, "put")
    yield f"s3://router-adapters/{prefix}"
    _kubectl("exec", gliclass_pod, "--", "python", "-c", UPLOAD, *args, "delete")


def test_service_identifies_the_pinned_checkpoint(served):
    health = httpx.get(f"{served}/health", timeout=10).json()

    assert {key: health[key] for key in ("status", "model", "model_revision")} == {
        "status": "ready",
        "model": REFERENCE["model"],
        "model_revision": REFERENCE["revision"],
    }


def test_the_base_model_scores_as_the_trainer_does(served):
    response = _classify(served)

    assert response.status_code == 200
    body = response.json()
    assert sorted(body) == ["answers", "model", "model_revision"]
    assert (body["model"], body["model_revision"]) == (
        REFERENCE["model"],
        REFERENCE["revision"],
    )
    (answer,) = body["answers"]
    assert answer["adapter_id"] is None
    _assert_scores(answer["predictions"], REFERENCE["base"])


def test_an_adapter_changes_only_its_own_requests(served, adapter_in_pod):
    adapter = {"id": f"test-{uuid.uuid4().hex}", "uri": adapter_in_pod}

    with_adapter = _answer(_classify(served, adapter))
    after = _answer(_classify(served))

    assert with_adapter["adapter_id"] == adapter["id"]
    _assert_scores(with_adapter["predictions"], REFERENCE["adapter"])
    _assert_scores(after["predictions"], REFERENCE["base"])


def test_each_question_of_a_request_is_scored_under_its_own_adapter(
    served, adapter_in_pod
):
    adapter = {"id": f"test-{uuid.uuid4().hex}", "uri": adapter_in_pod}

    answers = _classify(served, adapter, None, adapter).json()["answers"]

    assert [answer["adapter_id"] for answer in answers] == [
        adapter["id"],
        None,
        adapter["id"],
    ]
    for answer, reference in zip(answers, ("adapter", "base", "adapter")):
        _assert_scores(answer["predictions"], REFERENCE[reference])


def test_an_adapter_from_the_object_store_scores_as_recorded(served, adapter_in_minio):
    adapter = {"id": f"test-{uuid.uuid4().hex}", "uri": adapter_in_minio}

    answer = _answer(_classify(served, adapter))

    assert answer["adapter_id"] == adapter["id"]
    _assert_scores(answer["predictions"], REFERENCE["adapter"])


def test_interleaved_requests_never_score_with_another_requests_adapter(
    served, adapter_in_pod
):
    adapter = {"id": f"test-{uuid.uuid4().hex}", "uri": adapter_in_pod}
    _classify(served, adapter)
    plan = [(adapter, None) if i % 2 else (None, adapter) for i in range(16)]
    barrier = threading.Barrier(len(plan))

    def call(choices):
        barrier.wait()
        return choices, _classify(served, *choices).json()["answers"]

    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        results = list(pool.map(call, plan))

    for choices, answers in results:
        assert [answer["adapter_id"] for answer in answers] == [
            choice["id"] if choice else None for choice in choices
        ]
        for choice, answer in zip(choices, answers):
            _assert_scores(
                answer["predictions"], REFERENCE["adapter" if choice else "base"]
            )


def test_an_unloadable_adapter_is_a_named_424_and_the_next_request_is_served(
    served,
):
    adapter = {"id": f"test-{uuid.uuid4().hex}", "uri": "file:///nonexistent/adapter"}

    refused = _classify(served, None, adapter)
    after = _classify(served)

    assert refused.status_code == 424
    assert refused.json() == {
        "error": "adapter_unavailable",
        "adapter_id": adapter["id"],
        "adapter_uri": "file:///nonexistent/adapter",
        "reason": (
            "FileNotFoundError: adapter_config.json, adapter_model.safetensors "
            "missing under file:///nonexistent/adapter"
        ),
    }
    assert after.status_code == 200
    _assert_scores(_answer(after)["predictions"], REFERENCE["base"])


# Sentences of written answers the gateway served, each with the text of the
# item it cited.
CITED = [
    (
        "The maximum number of queries for classification is set to 16.",
        "CLASSIFY_MAX_QUERIES = 16",
    ),
    (
        "The furniture polish advert is tagged as 'product demo' and "
        "'household', rather than 'cleaning', following a tagging review.",
        "It is tagged 'product demo' and 'household', not 'cleaning', after the "
        "tagging review. The presenter in the lab coat counts as an actor, not "
        "an expert.",
    ),
    (
        "The query rewrite budget is set based on the measured routed rewrite "
        "P95, calculated as 2.2 times that value, rounded to one decimal place.",
        "QUERY_REWRITE_BUDGET_S = round(2.2 * _MEASURED_ROUTED_REWRITE_P95_S, 1)",
    ),
]


def test_the_base_model_tells_a_sentences_own_source_from_another(served):
    from cogniverse_agents.answer_support import unsupported_sentences
    from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

    client = RemoteGliclassClient(served, REFERENCE["model"])
    sentences = [sentence for sentence, _ in CITED]
    sources = [source for _, source in CITED]

    own = unsupported_sentences(client, [(s, [t]) for s, t in CITED])
    other = unsupported_sentences(
        client,
        [(s, [sources[(i + 1) % 3]]) for i, s in enumerate(sentences)],
    )
    either = unsupported_sentences(
        client,
        [(s, [sources[(i + 1) % 3], sources[i]]) for i, s in enumerate(sentences)],
    )

    assert own == []
    assert other == sentences
    assert either == []


WANTS_AN_ANSWER = [
    "how long did the object store take to restore in the last drill",
    "what does the man use to start the fire and what colour is his shirt",
    "why did eleven jobs end up dead last week",
]
WANTS_ITEMS = [
    "knife spark campfire",
    "church bell ringing in a narrow street",
    "athlete spinning inside a netted cage before letting a discus go",
]


def test_the_base_model_tells_a_question_from_a_description_of_items(served):
    from cogniverse_core.common.models.model_loaders import (
        GliclassQuestion,
        RemoteGliclassClient,
    )
    from cogniverse_core.common.router_vocabulary import (
        ROUTER_QUERY_PREFIX,
        WANTS_CRITERIA,
        WANTS_INSTRUCTION,
    )

    queries = WANTS_AN_ANSWER + WANTS_ITEMS
    (answers,) = RemoteGliclassClient(served, REFERENCE["model"]).classify_questions(
        [f"{ROUTER_QUERY_PREFIX}{query}" for query in queries],
        [GliclassQuestion(WANTS_INSTRUCTION, WANTS_CRITERIA, None)],
    )

    assert [
        "answer" if answer["answer"] > answer["items"] else "items"
        for answer in answers
    ] == ["answer"] * 3 + ["items"] * 3


def test_a_request_over_the_character_limit_is_refused_and_the_next_is_served(
    served,
):
    question = {"instruction": REFERENCE["instruction"], "labels": REFERENCE["labels"]}
    long = httpx.post(
        f"{served}/classify",
        json={"queries": ["x" * 2000, "y" * 2001], "questions": [question]},
        timeout=60,
    )
    assert long.status_code == 422
    assert [(e["loc"], e["msg"]) for e in long.json()["detail"]] == [
        (
            ["body", "queries"],
            "Value error, queries hold 4001 characters, more than 4000",
        )
    ]

    assert _classify(served).status_code == 200
