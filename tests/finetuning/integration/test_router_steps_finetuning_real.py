"""The orchestrator trains, checks, registers and activates the router's
steps adapter from recorded requests and a mirrored open corpus, with the
adapter registry on real Vespa, experiments in real Phoenix and a tiny real
GLiClass base."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from cogniverse_core.common.router_vocabulary import (
    STEPS_CRITERIA,
    STEPS_INSTRUCTION,
)
from cogniverse_finetuning.dataset.open_router_corpus import (
    load_open_router_corpus,
    mirror_fetch,
)
from cogniverse_finetuning.dataset.router_dataset import group_split, read_steps_gate
from cogniverse_finetuning.dataset.router_steps import (
    load_written_steps,
    steps_examples,
)
from cogniverse_finetuning.evaluation.promotion import (
    STEPS_GATE_MIN_RIGHT,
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

LABELS = RouterLabels(instruction=STEPS_INSTRUCTION, criteria=dict(STEPS_CRITERIA))
# The mirrored open corpus is 44 video-worded queries; the several-steps
# requests are audio-worded and the two-part searches image-worded.
SEVERAL = three_word("audio")[::2]
TWO_PART = two_word("image")[:6]


@pytest.fixture
def steps_adapter(registry):
    """No active ``__system__`` steps adapter for one test. Adapters the test
    appends are deleted and whatever was active before is restored."""
    previous = registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_steps")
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


def _written(tmp_path) -> Path:
    rows = [
        {
            "query": query,
            "label": label,
            "group": f"tiny_video:{kind}{i}",
            "origin": f"{kind}:tiny_video:{kind}{i}",
        }
        for kind, label, queries in (
            ("several", "several", SEVERAL),
            ("two_part", "one", TWO_PART),
        )
        for i, query in enumerate(queries)
    ]
    path = tmp_path / "steps_written.json"
    path.write_text(json.dumps(rows))
    return path


def _gate(tmp_path) -> Path:
    """Ten audio-worded several-steps questions and ten video-worded
    one-search questions no run trains on."""
    several, one = three_word("audio")[1::2][:10], three_word("video")[:10]
    path = tmp_path / "steps_gate.json"
    path.write_text(
        json.dumps(
            {
                "questions": [{"steps": "several", "query": q} for q in several]
                + [{"steps": "one", "query": q} for q in one]
            }
        )
    )
    return path


def _config(tmp_path, base, manifest, root, gate, out="out"):
    return router_config(
        SYSTEM_TENANT_ID,
        "cogniverse-__system__-routing",
        base,
        tmp_path / out,
        agent_type="gateway_steps",
        router_sources=None,
        open_corpus_manifest=str(manifest),
        open_corpus_cache_dir=str(tmp_path / "open_cache"),
        open_corpus_uri=root,
        steps_written=str(_written(tmp_path)),
        steps_gate_questions=str(gate),
    )


def _gate_check(base, adapter_dir, gate_path) -> dict:
    """The gate result the adapter's own answers to the questions give."""
    questions = read_steps_gate(gate_path)
    predictions = ClassifierFinetuner.predict(
        base, adapter_dir, [q.query for q in questions], LABELS
    )
    return asdict(
        check_label_gate(
            [q.steps for q in questions],
            [max(p, key=p.get) == q.steps for p, q in zip(predictions, questions)],
            STEPS_GATE_MIN_RIGHT,
        )
    )


def _steps_adapter_ids(registry) -> set[str]:
    return {
        adapter.adapter_id
        for adapter in registry.list_adapters(SYSTEM_TENANT_ID)
        if adapter.agent_type == "gateway_steps"
    }


async def test_a_steps_run_registers_its_adapter_with_the_decision_its_scores_give(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    steps_adapter,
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
    steps_adapter.append(result.adapter_id)

    examples = steps_examples(
        load_written_steps(Path(config.steps_written), manifest),
        load_open_router_corpus(
            manifest, str(tmp_path / "open_cache"), mirror_fetch(root)
        ),
        config.seed,
    )
    rest, holdout = group_split(examples, config.router_holdout_fraction, config.seed)
    train, validation = group_split(
        rest, config.router_validation_fraction, config.seed
    )
    assert result.metrics["counts"] == {"several": 24, "two_part": 6, "open": 18}
    assert Counter(e.label for e in examples) == {"several": 24, "one": 24}
    assert (
        result.metrics["train_examples"],
        result.metrics["validation_examples"],
        result.metrics["holdout_examples"],
    ) == (len(train), len(validation), len(holdout))
    assert Counter(e.label for e in holdout) == {"several": 6, "one": 6}

    def right(adapter_dir):
        predictions = ClassifierFinetuner.predict(
            base, adapter_dir, [e.query for e in holdout], LABELS
        )
        return [max(p, key=p.get) == e.label for p, e in zip(predictions, holdout)]

    gate_check = _gate_check(base, result.adapter_path, gate)
    assert result.metrics["steps_gate"] == gate_check
    assert gate_check["passed"] is False
    assert gate_check["by_label"] == {
        "several": {"questions": 10, "candidate": 0, "needed": 9},
        "one": {"questions": 10, "candidate": 10, "needed": 10},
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
        registered.metrics["steps_gate"],
        registered.metrics["counts"],
    ) == (
        SYSTEM_TENANT_ID,
        "gateway_steps",
        "classifier",
        "classifier_lora",
        "inactive",
        gate_check,
        {"several": 24, "two_part": 6, "open": 18},
    )
    assert registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_steps") is None


async def test_a_steps_candidate_is_scored_against_the_active_steps_adapter(
    telemetry_manager,
    phoenix_container,
    registry,
    tmp_path,
    gliclass_loaded_from_checkpoint,
    minio,
    corpus_mirror,
    steps_adapter,
):
    base = str(tiny_gliclass(tmp_path / "base"))
    manifest, root = tiny_open_mirror(tmp_path, minio, corpus_mirror)
    gate = _gate(tmp_path)
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    first = await orchestrator.run(_config(tmp_path, base, manifest, root, gate))
    steps_adapter.append(first.adapter_id)
    registry.activate_adapter(first.adapter_id)

    second = await orchestrator.run(
        _config(tmp_path, base, manifest, root, gate, out="again")
    )
    steps_adapter.append(second.adapter_id)

    assert first.promotion.active_accuracy is None
    assert (
        second.promotion.decision,
        second.promotion.candidate_accuracy,
        second.promotion.active_accuracy,
        second.promotion.wins,
        second.promotion.losses,
    ) == ("keep", 0.5, 0.5, 0, 0)
    assert (
        registry.get_active_adapter(SYSTEM_TENANT_ID, "gateway_steps").adapter_id
        == first.adapter_id
    )
    assert registry.get_adapter(second.adapter_id).status == "inactive"


async def test_a_tenant_is_refused_a_steps_adapter_of_its_own(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = _steps_adapter_ids(registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                "acme",
                "cogniverse-acme-routing",
                str(tmp_path / "base"),
                tmp_path / "out",
                agent_type="gateway_steps",
            )
        )

    assert str(raised.value) == (
        "the steps adapter is trained for __system__, which every tenant is "
        "served by, not for acme"
    )
    assert _steps_adapter_ids(registry) == before


async def test_an_unreadable_steps_gate_fails_the_run_before_training(
    telemetry_manager, phoenix_container, registry, tmp_path
):
    missing = tmp_path / "no_gate.json"
    orchestrator = system_orchestrator(telemetry_manager, phoenix_container, registry)
    before = _steps_adapter_ids(registry)

    with pytest.raises(ValueError) as raised:
        await orchestrator.run(
            router_config(
                SYSTEM_TENANT_ID,
                "cogniverse-__system__-routing",
                str(tmp_path / "base"),
                tmp_path / "out",
                agent_type="gateway_steps",
                router_sources=None,
                steps_gate_questions=str(missing),
            )
        )

    assert str(raised.value) == f"steps gate questions {missing} could not be read"
    assert not (tmp_path / "out").exists()
    assert _steps_adapter_ids(registry) == before


async def test_a_mirror_missing_the_corpus_fails_the_steps_run_and_registers_nothing(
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
    before = _steps_adapter_ids(registry)

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.run(
            _config(tmp_path, base, manifest, f"{root}-absent", _gate(tmp_path))
        )

    assert str(raised.value).startswith("could not fetch open router source tiny_video")
    assert _steps_adapter_ids(registry) == before
    assert not (tmp_path / "out").exists()
