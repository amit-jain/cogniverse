"""The router service answers each question of a request under that
question's adapter, on a tiny real checkpoint with adapters the trainer
saved."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from cogniverse_cli.modal_inference.servers import gliclass as server
from fastapi.testclient import TestClient

from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
)
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = pytest.mark.unit

SOURCE = RouterLabels(
    instruction="Which collection should be searched to find what this search is looking for?",
    criteria={
        "video": "Videos: recordings with motion over time, showing actions and events",
        "image": "Photos and images: single still pictures",
        "audio": "Audio: sound recordings, music and speech, with no pictures",
    },
)
STEPS = RouterLabels(
    instruction="should this search find a single still or reports and tables ?",
    criteria={
        "one": "single pictures",
        "several": "reports with tables and forms",
    },
)
CONFIG = {
    "epochs": 2,
    "batch_size": 8,
    "learning_rate": 2e-3,
    "head_learning_rate": 1e-3,
    "lora_r": 4,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "seed": 13,
    "device": "cpu",
}
QUERIES = ["man lifting", "music speech", "forms reports"]
TEXTS = [f"{ROUTER_QUERY_PREFIX}{query}" for query in QUERIES]
TOLERANCE = 1e-6


def _rows(label: str, group: str, n: int) -> list[RouterExample]:
    words = ["man", "lifting", "yellow", "people", "music", "forms", "reports"]
    return [
        RouterExample(
            query=f"{words[i % len(words)]} {words[(i * 3 + 1) % len(words)]}",
            label=label,
            source="generated",
            group=f"{group}{i}",
            style="phrase",
            origin=f"item:{group}{i}",
        )
        for i in range(n)
    ]


async def _trained(base: str, out, labels: RouterLabels, toward: str) -> str:
    result = await ClassifierFinetuner(base_model=base, output_dir=str(out)).train(
        _rows(toward, "t", 16), labels, CONFIG, _rows(toward, "v", 4)
    )
    return result["adapter_path"]


@pytest.fixture
async def served(tmp_path, gliclass_loaded_from_checkpoint):
    """``(classifier, questions, expected)``: the service's classifier over a
    tiny checkpoint, the source question under an adapter trained toward
    video, the steps question under one trained toward several and the steps
    question with no adapter, and the trainer's own answer to each."""
    base = str(tiny_gliclass(tmp_path / "base"))
    source_dir = await _trained(base, tmp_path / "source", SOURCE, "video")
    steps_dir = await _trained(base, tmp_path / "steps", STEPS, "several")
    questions = {
        "source": server.Question(
            instruction=SOURCE.instruction,
            labels=SOURCE.criteria,
            adapter=server.AdapterRef(id="source-1", uri=f"file://{source_dir}"),
        ),
        "steps": server.Question(
            instruction=STEPS.instruction,
            labels=STEPS.criteria,
            adapter=server.AdapterRef(id="steps-1", uri=f"file://{steps_dir}"),
        ),
        "steps_base": server.Question(
            instruction=STEPS.instruction, labels=STEPS.criteria
        ),
    }
    questions["source_base"] = server.Question(
        instruction=SOURCE.instruction, labels=SOURCE.criteria
    )
    expected = {
        "source": ClassifierFinetuner.predict(base, source_dir, QUERIES, SOURCE),
        "steps": ClassifierFinetuner.predict(base, steps_dir, QUERIES, STEPS),
        "steps_base": ClassifierFinetuner.predict(base, None, QUERIES, STEPS),
        "source_base": ClassifierFinetuner.predict(base, None, QUERIES, SOURCE),
    }
    return server.Classifier(base), questions, expected


def _pass_sizes(classifier, monkeypatch) -> list[int]:
    """The rows of every forward pass of an encoder from here on, in order:
    the base model's and that of every copy an adapter is loaded on."""
    sizes: list[int] = []
    (encoder,) = [
        module
        for name, module in classifier.model.named_modules()
        if name.endswith("model.encoder_model")
    ]
    forward = type(encoder).forward

    def counted(self, *args, **kwargs):
        output = forward(self, *args, **kwargs)
        sizes.append(output[0].shape[0])
        return output

    monkeypatch.setattr(type(encoder), "forward", counted)
    return sizes


def _assert_answer(answer: list[dict], expected: list[dict]) -> None:
    assert [list(row) for row in answer] == [list(row) for row in expected]
    worst = max(
        abs(got[label] - want[label])
        for got, want in zip(answer, expected)
        for label in want
    )
    assert worst <= TOLERANCE, worst


def test_the_adapters_under_test_answer_differently(served):
    _, _, expected = served

    apart = max(
        abs(a[label] - b[label])
        for a, b in zip(expected["steps"], expected["steps_base"])
        for label in a
    )
    assert apart > 1e-3, apart


def test_each_question_is_answered_under_its_own_adapter(served):
    classifier, questions, expected = served
    asked = ["source", "steps", "steps_base", "source"]

    answers = classifier.classify(TEXTS, [questions[name] for name in asked])

    assert len(answers) == len(asked)
    for name, answer in zip(asked, answers):
        _assert_answer(answer, expected[name])
    assert list(classifier.adapters) == ["steps-1", "source-1"]


def test_questions_sharing_an_adapter_are_scored_in_one_pass(served, monkeypatch):
    classifier, questions, expected = served
    sizes = _pass_sizes(classifier, monkeypatch)
    asked = ["steps_base", "source", "source_base", "steps", "source"]

    answers = classifier.classify(TEXTS, [questions[name] for name in asked])

    # One pass for the base model's two questions (two and three labels),
    # one for the source adapter's two, one for the steps adapter's.
    assert sizes == [6, 6, 3]
    assert len(answers) == len(asked)
    for name, answer in zip(asked, answers):
        _assert_answer(answer, expected[name])


def test_a_question_is_scored_on_its_own_texts_in_the_pass_it_shares(
    served, monkeypatch
):
    classifier, questions, expected = served
    typed = ["forms", "people shoveling yellow reports", "music"]
    sizes = _pass_sizes(classifier, monkeypatch)
    prepare = classifier.pipe.prepare_inputs
    scored: list[tuple[list[str], list[str]]] = []

    def recorded(texts, labels, **kwargs):
        scored.append((list(texts), list(kwargs["prompt"])))
        return prepare(texts, labels, **kwargs)

    monkeypatch.setattr(classifier.pipe, "prepare_inputs", recorded)
    own = questions["source"].model_copy(
        update={"adapter": questions["steps"].adapter, "queries": typed}
    )
    own_alone = classifier.classify(typed, [own.model_copy(update={"queries": None})])
    del scored[:], sizes[:]

    answers = classifier.classify(TEXTS, [questions["steps"], own])

    assert scored == [
        (
            [*TEXTS, *typed],
            [questions["steps"].instruction] * 3 + [own.instruction] * 3,
        )
    ]
    assert sizes == [6]
    assert len(answers) == 2
    _assert_answer(answers[0], expected["steps"])
    _assert_answer(answers[1], own_alone[0])
    assert [list(answer) for answer in answers[1]] == [list(own.labels)] * 3


def test_a_pass_switches_no_adapter_and_shares_the_base_weights(served, monkeypatch):
    from peft import PeftModel

    classifier, questions, expected = served
    asked = ["source", "steps", "steps_base"]
    classifier.classify(TEXTS, [questions[name] for name in asked])
    switched: list[str] = []
    monkeypatch.setattr(
        PeftModel, "set_adapter", lambda self, name: switched.append(name)
    )
    monkeypatch.setattr(
        PeftModel, "disable_adapter", lambda self: switched.append("base")
    )

    answers = classifier.classify(TEXTS, [questions[name] for name in asked])

    assert switched == []
    for name, answer in zip(asked, answers):
        _assert_answer(answer, expected[name])
    assert sorted(classifier.adapted) == ["source-1", "steps-1"]
    base = dict(classifier.model.named_parameters())
    for adapted in classifier.adapted.values():
        held = {id(weights) for weights in adapted.parameters()}
        copied = [name for name, weights in base.items() if id(weights) not in held]
        assert copied == []
    assert not isinstance(classifier.model, PeftModel)


def test_the_least_recently_asked_adapter_makes_room_and_loads_again(
    served, monkeypatch
):
    classifier, questions, expected = served
    monkeypatch.setattr(server, "ADAPTER_SLOTS", 1)

    first = classifier.classify(TEXTS, [questions["source"]])
    held_first = (list(classifier.adapters), sorted(classifier.adapted))
    second = classifier.classify(TEXTS, [questions["steps"]])
    held_second = (list(classifier.adapters), sorted(classifier.adapted))
    again = classifier.classify(TEXTS, [questions["source"]])

    assert held_first == (["source-1"], ["source-1"])
    assert held_second == (["steps-1"], ["steps-1"])
    assert (list(classifier.adapters), sorted(classifier.adapted)) == (
        ["source-1"],
        ["source-1"],
    )
    _assert_answer(first[0], expected["source"])
    _assert_answer(second[0], expected["steps"])
    _assert_answer(again[0], expected["source"])


def test_more_rows_than_one_pass_takes_are_scored_in_passes_of_sixteen(
    served, monkeypatch
):
    classifier, questions, expected = served
    texts = (TEXTS * 6)[:16]
    one = classifier.classify(texts, [questions["steps"]])
    sizes = _pass_sizes(classifier, monkeypatch)

    answers = classifier.classify(
        texts, [questions["steps"], questions["steps_base"], questions["steps"]]
    )

    assert sizes == [16, 16, 16]
    assert len(answers) == 3
    _assert_answer(answers[0], one[0])
    _assert_answer(answers[1], (expected["steps_base"] * 6)[:16])
    _assert_answer(answers[2], one[0])
    _assert_answer(one[0], (expected["steps"] * 6)[:16])


def test_the_route_returns_one_answer_per_question_with_its_adapter_id(
    served, monkeypatch
):
    classifier, questions, expected = served
    monkeypatch.setattr(server, "_classifier", classifier)

    response = TestClient(server.app).post(
        "/classify",
        json={
            "queries": TEXTS,
            "questions": [
                questions["source"].model_dump(),
                questions["steps_base"].model_dump(),
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert sorted(body) == ["answers", "model", "model_revision"]
    assert (body["model"], body["model_revision"]) == (
        server.MODEL_ID,
        server.MODEL_REVISION,
    )
    assert [answer["adapter_id"] for answer in body["answers"]] == ["source-1", None]
    _assert_answer(body["answers"][0]["predictions"], expected["source"])
    _assert_answer(body["answers"][1]["predictions"], expected["steps_base"])


def test_concurrent_requests_never_score_with_another_questions_adapter(
    served, monkeypatch
):
    classifier, questions, expected = served
    loads: list[str] = []
    load = classifier._load_adapter

    def counted(adapter):
        loads.append(adapter.id)
        load(adapter)

    monkeypatch.setattr(classifier, "_load_adapter", counted)
    plans = [
        ["source", "steps"],
        ["steps", "source"],
        ["steps_base", "source"],
        ["steps", "steps_base"],
    ] * 2
    barrier = threading.Barrier(len(plans))

    def ask(plan):
        barrier.wait()
        return classifier.classify(TEXTS, [questions[name] for name in plan])

    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        results = list(pool.map(ask, plans))

    for plan, answers in zip(plans, results):
        for name, answer in zip(plan, answers):
            _assert_answer(answer, expected[name])
    assert sorted(loads) == ["source-1", "steps-1"]


def test_a_question_whose_adapter_cannot_load_fails_the_request_by_name(
    served, monkeypatch, tmp_path
):
    classifier, questions, expected = served
    monkeypatch.setattr(server, "_classifier", classifier)
    missing = tmp_path / "missing"
    broken = server.Question(
        instruction=STEPS.instruction,
        labels=STEPS.criteria,
        adapter=server.AdapterRef(id="steps-2", uri=f"file://{missing}"),
    )
    client = TestClient(server.app)

    refused = client.post(
        "/classify",
        json={
            "queries": TEXTS,
            "questions": [questions["source"].model_dump(), broken.model_dump()],
        },
    )
    after = client.post(
        "/classify",
        json={
            "queries": TEXTS,
            "questions": [
                questions["source"].model_dump(),
                questions["steps"].model_dump(),
            ],
        },
    )

    assert refused.status_code == 424
    assert refused.json() == {
        "error": "adapter_unavailable",
        "adapter_id": "steps-2",
        "adapter_uri": f"file://{missing}",
        "reason": (
            "FileNotFoundError: adapter_config.json, adapter_model.safetensors "
            f"missing under file://{missing}"
        ),
    }
    assert after.status_code == 200
    answers = after.json()["answers"]
    assert [answer["adapter_id"] for answer in answers] == ["source-1", "steps-1"]
    _assert_answer(answers[0]["predictions"], expected["source"])
    _assert_answer(answers[1]["predictions"], expected["steps"])
    assert list(classifier.adapters) == ["source-1", "steps-1"]


def test_the_classifier_holds_its_model_on_the_device_it_was_given(
    tmp_path, gliclass_loaded_from_checkpoint
):
    import torch

    base = str(tiny_gliclass(tmp_path / "base"))

    loaded = server.Classifier(base, device="cpu")

    assert loaded.device == "cpu"
    assert {p.device for p in loaded.model.parameters()} == {torch.device("cpu")}


def test_a_gpu_device_the_process_cannot_see_refuses_to_load(
    tmp_path, monkeypatch, gliclass_loaded_from_checkpoint
):
    import torch

    base = str(tiny_gliclass(tmp_path / "base"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError) as refused:
        server.Classifier(base, device="cuda")

    assert str(refused.value) == (
        f"gliclass: DEVICE=cuda but torch {torch.__version__} sees no GPU"
    )


def test_health_reports_the_device_the_model_runs_on(served, monkeypatch):
    classifier, questions, _ = served
    monkeypatch.setattr(server, "_classifier", classifier)
    classifier.classify(TEXTS, [questions["source"]])

    response = TestClient(server.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model": server.MODEL_ID,
        "model_revision": server.MODEL_REVISION,
        "adapters_loaded": 1,
        "device": "cpu",
    }
