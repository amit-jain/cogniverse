"""The GLiClass sidecar's request contract and adapter fetch, without its model.

Questions answered under their own adapters are tested on a tiny checkpoint
in ``tests/finetuning/test_router_service_questions.py``, and parity of the
served model with the trainer against the cluster's pod in
``tests/cli/integration/test_gliclass_image_serving.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from cogniverse_cli.modal_inference.servers import gliclass as server
from fastapi.testclient import TestClient

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.system.minio_test_manager import MinIOTestManager

LABELS = {"video": "a video clip", "image": "a still image"}
ADAPTER_CONFIG = b'{"peft_type": "LORA", "r": 16}'
ADAPTER_WEIGHTS = b"\x00safetensors-bytes\x01"


def test_the_client_splits_requests_at_the_servers_query_limit():
    from cogniverse_core.common.models.model_loaders import (
        GLICLASS_MAX_QUERIES_PER_REQUEST,
    )

    assert server.CLASSIFY_MAX_QUERIES == GLICLASS_MAX_QUERIES_PER_REQUEST == 16


def test_the_client_splits_requests_at_the_servers_character_limit():
    from cogniverse_core.common.models.model_loaders import (
        GLICLASS_MAX_CHARS_PER_REQUEST,
    )

    assert server.CLASSIFY_MAX_CHARS == GLICLASS_MAX_CHARS_PER_REQUEST == 4000


def test_queries_holding_exactly_the_character_limit_pass_validation():
    request = server.ClassifyRequest(
        queries=["x" * 2000, "y" * 2000],
        questions=[{"instruction": "", "labels": LABELS}],
    )

    assert [len(q) for q in request.queries] == [2000, 2000]


def test_the_server_pins_the_shipped_spec():
    spec = get_inference_service_spec("gliclass")

    assert (server.MODEL_ID, server.MODEL_REVISION) == (
        spec.model_id,
        spec.model_revision,
    )


@pytest.mark.parametrize("value", ["cpu", "cuda"])
def test_a_supported_device_is_taken_as_given(value):
    assert server.resolve_device(value) == value


@pytest.mark.parametrize("value", ["rocm", "cuda:0", "gpu", ""])
def test_any_other_device_is_refused_by_name(value):
    with pytest.raises(RuntimeError) as refused:
        server.resolve_device(value)

    assert str(refused.value) == f"DEVICE must be cpu or cuda, not {value!r}"


def _body(queries=("a",), questions=None, **extra):
    question = {"instruction": "", "labels": LABELS}
    return {
        "queries": list(queries),
        "questions": [question] if questions is None else questions,
        **extra,
    }


@pytest.mark.parametrize(
    "body, loc, message",
    [
        (
            _body(model="x/y"),
            ["body", "model"],
            "Value error, model must equal knowledgator/gliclass-v4-edge",
        ),
        (
            _body(questions=[{"instruction": "", "labels": {"video": "a clip"}}]),
            ["body", "questions", 0, "labels"],
            "Dictionary should have at least 2 items after validation, not 1",
        ),
        (
            _body(queries=["a", "  "]),
            ["body", "queries"],
            "Value error, every query must be non-empty",
        ),
        (
            _body(queries=[]),
            ["body", "queries"],
            "List should have at least 1 item after validation, not 0",
        ),
        (
            _body(queries=["a"] * 17),
            ["body", "queries"],
            "List should have at most 16 items after validation, not 17",
        ),
        (
            _body(queries=["x" * 2000, "y" * 2001]),
            ["body", "queries"],
            "Value error, queries hold 4001 characters, more than 4000",
        ),
        (
            {"queries": ["a"], "instruction": "", "labels": LABELS},
            ["body", "questions"],
            "Field required",
        ),
        (
            _body(questions=[]),
            ["body", "questions"],
            "List should have at least 1 item after validation, not 0",
        ),
        (
            _body(questions=[{"instruction": "", "labels": LABELS}] * 6),
            ["body", "questions"],
            "List should have at most 5 items after validation, not 6",
        ),
        (
            _body(
                queries=["a", "b"],
                questions=[
                    {"instruction": "", "labels": LABELS},
                    {"instruction": "", "labels": LABELS, "queries": ["a"]},
                ],
            ),
            ["body"],
            "Value error, question 1 holds 1 queries, not the request's 2",
        ),
        (
            _body(
                questions=[{"instruction": "", "labels": LABELS, "queries": [" "]}],
            ),
            ["body", "questions", 0, "queries"],
            "Value error, every query must be non-empty",
        ),
        (
            _body(
                questions=[
                    {"instruction": "", "labels": LABELS, "queries": ["x" * 4001]}
                ],
            ),
            ["body", "questions", 0, "queries"],
            "Value error, queries hold 4001 characters, more than 4000",
        ),
    ],
    ids=[
        "another-model",
        "one-label",
        "blank-query",
        "no-queries",
        "too-many-queries",
        "too-many-characters",
        "no-questions-field",
        "no-questions",
        "too-many-questions",
        "own-queries-not-one-per-query",
        "blank-own-query",
        "too-many-own-characters",
    ],
)
def test_a_request_the_router_cannot_score_is_refused(body, loc, message):
    response = TestClient(server.app).post("/classify", json=body)

    assert response.status_code == 422
    assert [(e["loc"], e["msg"]) for e in response.json()["detail"]] == [(loc, message)]


def test_five_questions_one_with_its_own_queries_pass_validation():
    question = {"instruction": "", "labels": LABELS}
    request = server.ClassifyRequest(
        queries=["search: a", "search: b"],
        questions=[question] * 4 + [{**question, "queries": ["a", "b"]}],
    )

    assert [q.queries for q in request.questions] == [None] * 4 + [["a", "b"]]


def test_rows_are_split_into_passes_at_the_row_and_character_limits():
    # 17 one-character rows: the 17th starts a pass. Then 1500 + 1500 fit
    # with it, a third 1500 would make 4501, and a 4000 row fills a pass.
    lengths = [1] * 17 + [1500, 1500, 1500, 4000, 7]
    rows = [(position % 3, "x" * n) for position, n in enumerate(lengths)]

    split = server.passes(rows)

    assert [[len(text) for _, text in scored] for scored in split] == [
        [1] * 16,
        [1, 1500, 1500],
        [1500],
        [4000],
        [7],
    ]
    assert [row for scored in split for row in scored] == rows


def _adapter_dir(path, *, weights: bool = True):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_bytes(ADAPTER_CONFIG)
    if weights:
        (path / "adapter_model.safetensors").write_bytes(ADAPTER_WEIGHTS)
    return path


def test_a_local_adapter_resolves_to_its_own_directory(tmp_path):
    adapter = _adapter_dir(tmp_path / "t1")

    assert server.fetch_adapter(f"file://{adapter}", tmp_path / "cache", "t1") == (
        adapter
    )
    assert server.fetch_adapter(str(adapter), tmp_path / "cache", "t1") == adapter


def test_a_local_adapter_without_its_weights_names_the_missing_file(tmp_path):
    adapter = _adapter_dir(tmp_path / "t1", weights=False)

    with pytest.raises(FileNotFoundError) as caught:
        server.fetch_adapter(f"file://{adapter}", tmp_path / "cache", "t1")

    assert str(caught.value) == (
        f"adapter_model.safetensors missing under file://{adapter}"
    )


def test_an_unsupported_scheme_is_refused(tmp_path):
    with pytest.raises(ValueError) as caught:
        server.fetch_adapter("gs://bucket/adapters/t1", tmp_path, "t1")

    assert str(caught.value) == "unsupported adapter URI scheme 'gs'"


def test_an_s3_adapter_without_the_object_store_endpoint_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)

    with pytest.raises(RuntimeError) as caught:
        server.fetch_adapter("s3://adapters/t1", tmp_path, "t1")

    assert str(caught.value) == "s3:// adapters need MINIO_ENDPOINT"


@pytest.fixture(scope="module")
def minio():
    manager = MinIOTestManager()
    instance = manager.start()
    try:
        yield instance
    finally:
        manager.stop()


@pytest.fixture
def object_store(minio, monkeypatch):
    monkeypatch.setenv("MINIO_ENDPOINT", minio.endpoint)
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio.access_key)
    monkeypatch.setenv("MINIO_SECRET_KEY", minio.secret_key)
    client = minio.boto3_client()
    client.create_bucket(Bucket="adapters")
    yield client
    for page in client.get_paginator("list_objects_v2").paginate(Bucket="adapters"):
        for obj in page.get("Contents", []):
            client.delete_object(Bucket="adapters", Key=obj["Key"])
    client.delete_bucket(Bucket="adapters")


@pytest.mark.integration
@pytest.mark.requires_docker
def test_an_s3_adapter_is_fetched_byte_for_byte_replacing_a_stale_copy(
    object_store, tmp_path
):
    object_store.put_object(
        Bucket="adapters", Key="tenant/t1/adapter_config.json", Body=ADAPTER_CONFIG
    )
    object_store.put_object(
        Bucket="adapters",
        Key="tenant/t1/adapter_model.safetensors",
        Body=ADAPTER_WEIGHTS,
    )
    object_store.put_object(
        Bucket="adapters", Key="tenant/t10/adapter_config.json", Body=b"other"
    )
    stale = tmp_path / "t1" / "stale.bin"
    stale.parent.mkdir()
    stale.write_bytes(b"from an earlier fetch")

    fetched = server.fetch_adapter("s3://adapters/tenant/t1", tmp_path, "t1")

    assert fetched == tmp_path / "t1"
    assert {p.name: p.read_bytes() for p in fetched.iterdir()} == {
        "adapter_config.json": ADAPTER_CONFIG,
        "adapter_model.safetensors": ADAPTER_WEIGHTS,
    }


@pytest.mark.integration
@pytest.mark.requires_docker
def test_an_s3_prefix_without_the_weights_is_refused(object_store, tmp_path):
    object_store.put_object(
        Bucket="adapters", Key="tenant/t2/adapter_config.json", Body=ADAPTER_CONFIG
    )

    with pytest.raises(FileNotFoundError) as caught:
        server.fetch_adapter("s3://adapters/tenant/t2", tmp_path, "t2")

    assert str(caught.value) == (
        "adapter_model.safetensors missing under s3://adapters/tenant/t2"
    )


def test_each_router_image_variant_defaults_to_the_device_its_torch_serves():
    from cogniverse_cli.images import DEVICE_IMAGE_BUILDS

    dockerfile = (
        Path(__file__).resolve().parents[2] / "deploy" / "gliclass" / "Dockerfile"
    ).read_text()
    defaults = dict(
        re.findall(
            r"^FROM \$\{\w+\} AS (\w+)-base\nENV DEVICE=(\S+)$", dockerfile, re.M
        )
    )
    backend_case = dockerfile.split('RUN case "$TORCH_BACKEND" in')[1].split("esac")[0]

    assert defaults == {"rocm": "cuda", "cuda": "cuda", "cpu": "cpu"}
    assert set(defaults) == set(DEVICE_IMAGE_BUILDS["gliclass"][0])
    assert {server.resolve_device(device) for device in defaults.values()} == {
        "cpu",
        "cuda",
    }
    assert re.findall(r"^\s+([\w*]+)\) ", backend_case, re.M) == [
        "rocm",
        "cuda",
        "cpu",
        "*",
    ]
    assert backend_case.rstrip().endswith(
        """*) echo "unknown TORCH_BACKEND '$TORCH_BACKEND'" >&2; exit 1 ;; \\"""
    )
