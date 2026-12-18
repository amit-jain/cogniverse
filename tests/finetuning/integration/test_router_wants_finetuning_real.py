"""The orchestrator trains, checks, registers and activates the router's
wants adapter from recorded requests and a mirrored open corpus, with the
adapter registry on real Vespa, experiments in real Phoenix and a tiny real
GLiClass base."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from cogniverse_core.common.router_vocabulary import (
    WANTS_CRITERIA,
    WANTS_INSTRUCTION,
)
from cogniverse_finetuning.dataset.open_router_corpus import (
    load_open_router_corpus,
    mirror_fetch,
)
from cogniverse_finetuning.dataset.router_dataset import group_split, read_wants_gate
from cogniverse_finetuning.dataset.router_steps import load_written_steps
from cogniverse_finetuning.dataset.router_wants import (
    load_written_wants,
    wants_examples,
)
from cogniverse_finetuning.evaluation.promotion import (
    WANTS_GATE_MIN_RIGHT,
    check_label_gate,
    decide_promotion,
)
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
)
from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from tests.finetuning.integration.router_real import (
    router_config,
    system_orchestrator,
    three_word,
    tiny_open_mirror,
    two_word,
)
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = pytest.mark.integration

LABELS = RouterLabels(instruction=WANTS_INSTRUCTION, criteria=dict(WANTS_CRITERIA))
# The mirrored open corpus is 44 video-worded queries, none a question; the
# written questions are audio-worded, the several-steps requests and the
# two-part searches image-worded.
QUESTIONS = three_word("audio")[::2]
SEVERAL = three_word("image")[:8]
TWO_PART = two_word("image")[:6]
SEVERAL_TAKEN = 6


@pytest.fixture
def wants_adapter(registry):
    """No active ``__system__`` wants adapter for one test. Adapters the test
    appends are deleted and whatever was active before is restored."""
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_wants")
    if previous is not None:
        registry.deactivate_adapter(previous.adapter_id)
    owned = []
    try:
        yield owned
    finally:
        for adapter_id in owned:
            registry.delete_adapter(adapter_id)
        if previous is not None:
            registry.activate_adapter(previous.adapter_id)


def _rows(kinds) -> list[dict]:
    return [
        {
            "query": query,
            "label": label,
            "group": f"tiny_video:{kind}{i}",
            "origin": f"{kind}:tiny_video:{kind}{i}",
        }
        for kind, label, queries in kinds
        for i, query in enumerate(queries)
    ]


def _written(tmp_path) -> tuple[Path, Path]:
    """The recorded wants requests and the recorded steps requests."""
    wants, steps = tmp_path / "wants_written.json", tmp_path / "steps_written.json"
    wants.write_text(json.dumps(_rows([("question", "answer", QUESTIONS)])))
    steps.write_text(
        json.dumps(
            _rows([("several", "several", SEVERAL), ("two_part", "one", TWO_PART)])
        )
    )
    return wants, steps


def _gate(tmp_path) -> Path:
    """Ten audio-worded questions and ten video-worded item searches no run
    trains on."""
    answer, items = three_word("audio")[1::2][:10], three_word("video")[:10]
    path = tmp_path / "wants_gate.json"
    path.write_text(
        json.dumps(
            {
                "questions": [{"wants": "answer", "query": q} for q in answer]
                + [{"wants": "items", "query": q} for q in items]
            }
        )
    )
    return path


def _config(tmp_path, base, manifest, root, gate, out="out"):
    wants, steps = _written(tmp_path)
    return router_config(
        SYSTEM_TENANT_ID,
        "cogniverse-__system__-routing",
        base,
        tmp_path / out,
        agent_type="gateway_wants",
        router_sources=None,
        open_corpus_manifest=str(manifest),
        open_corpus_cache_dir=str(tmp_path / "open_cache"),
        open_corpus_uri=root,
        wants_written=str(wants),
        steps_written=str(steps),
        wants_gate_questions=str(gate),
        wants_several_steps=SEVERAL_TAKEN,
        wants_open_questions=0,
    )


def _gate_check(base, adapter_dir, gate_path) -> dict:
    """The gate result the adapter's own answers to the questions give."""
    questions = read_wants_gate(gate_path)
    predictions = ClassifierFinetuner.predict(
        base, adapter_dir, [q.query for q in questions], LABELS
    )
    return asdict(
        check_label_gate(
            [q.wants for q in questions],
            [max(p, key=p.get) == q.wants for p, q in zip(predictions, questions)],
            WANTS_GATE_MIN_RIGHT,
        )
    )


def _wants_adapter_ids(registry) -> set[str]:
    return {
        adapter.adapter_id
        for adapter in registry.list_adapters(SYSTEM_TENANT_ID)
        if adapter.agent_type == "gateway_wants"
    }


async def test_a_wants_run_registers_its_adapter_with_the_decision_its_scores_give(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    wants_adapter,
):
    """The tiny base answers every query alike, so the candidate is right on
    one label's half of the balanced holdout and of the gate: it is
    registered, scored and kept out of serving."""
    base = str(tiny_gliclass(tmp_path / "base"))
    manifest, root = tiny_open_mirror(tmp_path, minio, corpus_mirror)
    gate = _gate(tmp_path)
    config = _config(tmp_path, base, manifest, root, gate)

    result = await system_orchestrator(
        telemetry_manager, phoenix_container, registry
    ).run(config)
    wants_adapter.append(result.adapter_id)

    examples = wants_examples(
        load_written_wants(Path(config.wants_written), manifest),
        load_written_steps(Path(config.steps_written), manifest),
        load_open_router_corpus(
            manifest, str(tmp_path / "open_cache"), mirror_fetch(root)
        ),
        SEVERAL_TAKEN,
        0,
        config.seed,
    )
    rest, holdout = group_split(examples, config.router_holdout_fraction, config.seed)
    train, validation = group_split(
        rest, config.router_validation_fraction, config.seed
    )
    assert result.metrics["counts"] == {
        "question": 24,
        "several": 6,
        "two_part": 6,
        "open": 24,
    }
    assert Counter(e.label for e in examples) == {"answer": 30, "items": 30}
    assert (
        result.metrics["train_examples"],
        result.metrics["validation_examples"],
        result.metrics["holdout_examples"],
    ) == (len(train), len(validation), len(holdout))
    assert Counter(e.label for e in holdout) == {"answer": 8, "items": 8}

    def right(adapter_dir):
        predictions = ClassifierFinetuner.predict(
            base, adapter_dir, [e.query for e in holdout], LABELS
        )
        return [max(p, key=p.get) == e.label for p, e in zip(predictions, holdout)]

    gate_check = _gate_check(base, result.adapter_path, gate)
    assert result.metrics["wants_gate"] == gate_check
    assert gate_check["passed"] is False
    assert gate_check["by_label"] == {
        "answer": {"questions": 10, "candidate": 10, "needed": 9},
        "items": {"questions": 10, "candidate": 0, "needed": 10},
    }
    expected = decide_promotion(
        right(result.adapter_path), right(None), None, gate_passed=False
    )
    assert result.promotion == expected
    assert (expected.decision, expected.candidate_accuracy, expected.gate_passed) == (
        "keep",
        0.5,
        False,
    )
    assert result.metrics["promotion"] == asdict(expected)
    stored = json.loads((Path(result.adapter_path) / "router_labels.json").read_text())
    assert RouterLabels.from_dict(stored) == LABELS
    registered = registry.get_adapter(result.adapter_id)
    assert (
        registered.tenant_id,
        registered.agent_type,
        registered.model_type,
        registered.training_method,
        registered.status,
        registered.metrics["wants_gate"],
        registered.metrics["counts"],
    ) == (
        SYSTEM_TENANT_ID,
        "gateway_wants",
        "classifier",
        "classifier_lora",
        "inactive",
        gate_check,
        {"question": 24, "several": 6, "two_part": 6, "open": 24},
    )
    assert registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_wants") is None


async def test_a_wants_candidate_is_scored_against_the_active_wants_adapter(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    wants_adapter,
):
    base = str(tiny_gliclass(tmp_path / "base"))
    manifest, root = tiny_open_mirror(tmp_path, minio, corpus_mirror)
    gate = _gate(tmp_path)
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    first = await orchestrator.run(_config(tmp_path, base, manifest, root, gate))
    wants_adapter.append(first.adapter_id)
    registry.activate_adapter(first.adapter_id)

    second = await orchestrator.run(
        _config(tmp_path, base, manifest, root, gate, out="again")
    )
    wants_adapter.append(second.adapter_id)

    assert first.promotion.active_accuracy is None
    assert (
        second.promotion.decision,
        second.promotion.candidate_accuracy,
        second.promotion.active_accuracy,
        second.promotion.wins,
        second.promotion.losses,
    ) == ("keep", 0.5, 0.5, 0, 0)
    assert (
        registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_wants").adapter_id
        == first.adapter_id
    )
    assert registry.get_adapter(second.adapter_id).status == "inactive"


async def test_a_tenant_is_refused_a_wants_adapter_of_its_own(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = _wants_adapter_ids(registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                "acme",
                "cogniverse-acme-routing",
                str(tmp_path / "base"),
                tmp_path / "out",
                agent_type="gateway_wants",
            )
        )

    assert str(raised.value) == (
        "the wants adapter is trained for __system__, which every tenant is "
        "served by, not for acme"
    )
    assert _wants_adapter_ids(registry) == before


async def test_an_unreadable_wants_gate_fails_the_run_before_training(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    missing = tmp_path / "no_gate.json"
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = _wants_adapter_ids(registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                str(tmp_path / "base"),
                tmp_path / "out",
                agent_type="gateway_wants",
                router_sources=None,
                wants_gate_questions=str(missing),
            )
        )

    assert str(raised.value) == f"wants gate questions {missing} could not be read"
    assert not (tmp_path / "out").exists()
    assert _wants_adapter_ids(registry) == before


async def test_a_mirror_missing_the_corpus_fails_the_wants_run_and_registers_nothing(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
):
    base = str(tiny_gliclass(tmp_path / "base"))
    manifest, root = tiny_open_mirror(tmp_path, minio, corpus_mirror)
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = _wants_adapter_ids(registry)

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.run(
            _config(tmp_path, base, manifest, f"{root}-absent", _gate(tmp_path))
        )

    assert str(raised.value).startswith("could not fetch open router source tiny_video")
    assert _wants_adapter_ids(registry) == before
    assert not (tmp_path / "out").exists()
