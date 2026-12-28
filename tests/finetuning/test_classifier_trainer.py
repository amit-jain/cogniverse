"""LoRA training of a GLiClass index router on a tiny real checkpoint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.training.classifier_trainer import (
    SCORING_BATCH,
    ClassifierFinetuner,
    RouterLabels,
    batch_label_set,
    holdout_label_sets,
    random_label_set,
)
from cogniverse_finetuning.training.errors import LoRAApplicationError
from tests.utils.tiny_gliclass import tiny_gliclass

pytestmark = pytest.mark.unit

LABELS = RouterLabels(
    instruction="Which collection should be searched to find what this search is looking for?",
    criteria={
        "video": "Videos: recordings with motion over time, showing actions and events",
        "image": "Photos and images: single still pictures",
        "audio": "Audio: sound recordings, music and speech, with no pictures",
        "document": "Documents: PDFs and scanned pages such as forms and reports",
    },
)
CONFIG = {
    "epochs": 2,
    "batch_size": 8,
    "learning_rate": 2e-4,
    "head_learning_rate": 1e-5,
    "lora_r": 4,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "seed": 13,
    "device": "cpu",
}
WORDS = [
    "man",
    "lifting",
    "yellow",
    "people",
    "shoveling",
    "music",
    "speech",
    "forms",
    "reports",
    "tables",
    "photos",
    "pictures",
]


def _examples(n: int, label_of, group: str = "g") -> list[RouterExample]:
    rows = []
    for i in range(n):
        query = f"{WORDS[i % len(WORDS)]} {WORDS[(i * 5 + 3) % len(WORDS)]}"
        label = label_of(i)
        rows.append(
            RouterExample(
                query=query,
                label=label,
                source="generated",
                group=f"{group}{i}",
                style="phrase",
                origin=f"item:{group}{i}",
            )
        )
    return rows


VALIDATION = _examples(4, lambda i: list(LABELS.criteria)[i % 4], group="v")
# Training toward one label lowers its validation loss every epoch, so the
# trained weights, not the starting ones, are saved.
VIDEO = _examples(16, lambda i: "video")
VIDEO_VALIDATION = _examples(4, lambda i: "video", group="v")


@pytest.fixture
def base(tmp_path, gliclass_loaded_from_checkpoint):
    return str(tiny_gliclass(tmp_path / "base"))


def test_a_gpu_device_torch_cannot_see_is_refused_before_training(base, tmp_path):
    """A pod without GPU access must not train for hours on CPU: a run given
    a GPU device fails at once when torch sees no GPU (devices hidden here)."""
    import os
    import subprocess
    import sys

    script = f"""
import asyncio, json
from tests.finetuning.test_classifier_trainer import CONFIG, LABELS, VIDEO, VIDEO_VALIDATION
from cogniverse_finetuning.training.classifier_trainer import ClassifierFinetuner
finetuner = ClassifierFinetuner(base_model={base!r}, output_dir={str(tmp_path / "out")!r})
try:
    asyncio.run(finetuner.train(VIDEO, LABELS, {{**CONFIG, "device": "cuda"}}, VIDEO_VALIDATION))
except RuntimeError as exc:
    print(json.dumps(str(exc)))
"""
    run = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert run.stdout.strip().splitlines()[-1] == json.dumps(
        "classifier training was given device 'cuda', but torch sees no GPU"
    ), run.stderr[-2000:]
    assert not (tmp_path / "out").exists()


async def test_lora_wraps_every_attention_and_dense_linear(base, tmp_path):
    import torch
    from gliclass import GLiClassModel
    from safetensors.torch import load_file

    finetuner = ClassifierFinetuner(base_model=base, output_dir=str(tmp_path / "out"))
    result = await finetuner.train(VIDEO, LABELS, CONFIG, VIDEO_VALIDATION)

    layers = GLiClassModel.from_pretrained(base).config.encoder_config.num_hidden_layers
    assert result["metrics"]["wrapped_linears"] == 6 * layers
    assert result["metrics"]["device"] == "cpu"
    assert [e["epoch"] for e in result["metrics"]["epochs"]] == [1, 2]
    assert result["metrics"]["best_epoch"] == 2
    saved = load_file(f"{result['adapter_path']}/adapter_model.safetensors")
    lora_keys = {k for k in saved if "lora_" in k}
    assert len(lora_keys) == 2 * 6 * layers
    assert {
        k.split("encoder_model.")[1].split(".lora_")[0].split(".")[-1]
        for k in lora_keys
    } == {
        "query_proj",
        "key_proj",
        "value_proj",
        "dense",
    }
    trained = ClassifierFinetuner.load(base, result["adapter_path"])
    original = GLiClassModel.from_pretrained(base)
    base_weights = {
        name: tensor
        for name, tensor in original.state_dict().items()
        if name.startswith("model.encoder_model.")
    }
    merged = trained.get_base_model().state_dict()

    def served_name(name):
        if name in merged:
            return name
        module, leaf = name.rsplit(".", 1)
        return f"{module}.base_layer.{leaf}"

    changed = [
        name
        for name, tensor in base_weights.items()
        if not torch.equal(merged[served_name(name)], tensor)
    ]
    assert changed == []
    head_names = [n for n in original.state_dict() if n.startswith("model.scorer.")]
    assert head_names != []
    assert any(
        not torch.equal(
            original.state_dict()[n],
            trained.get_base_model().state_dict()[
                n.replace("model.scorer.", "model.scorer.modules_to_save.default.")
            ],
        )
        for n in head_names
    )


def test_a_mixed_bfloat16_checkpoint_loads_every_weight_exactly(base, tmp_path):
    """Like gliclass-v4-edge: a bfloat16 encoder, float32 heads, and a config
    declaring bfloat16."""
    import torch
    from gliclass import GLiClassModel
    from safetensors.torch import load_file

    mixed = tmp_path / "mixed"
    model = GLiClassModel.from_pretrained(base, dtype=torch.float32)
    model.model.encoder_model.to(torch.bfloat16)
    model.save_pretrained(mixed)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (mixed / name).write_bytes((Path(base) / name).read_bytes())
    config = json.loads((mixed / "config.json").read_text())
    (mixed / "config.json").write_text(json.dumps({**config, "dtype": "bfloat16"}))
    stored = {
        k.replace("LayerNorm.gamma", "LayerNorm.weight").replace(
            "LayerNorm.beta", "LayerNorm.bias"
        ): v
        for k, v in load_file(str(mixed / "model.safetensors")).items()
    }
    assert {str(t.dtype) for t in stored.values()} == {
        "torch.bfloat16",
        "torch.float32",
    }

    loaded = ClassifierFinetuner.load(str(mixed), None).state_dict()

    assert {loaded[k].dtype for k in stored} == {torch.float32}
    assert (
        sorted(k for k in stored if not torch.equal(loaded[k], stored[k].float())) == []
    )


async def test_every_head_outside_the_encoder_trains_and_is_saved(base, tmp_path):
    import torch
    from gliclass import GLiClassModel
    from safetensors.torch import load_file

    result = await ClassifierFinetuner(base, str(tmp_path / "out")).train(
        VIDEO, LABELS, CONFIG, VIDEO_VALIDATION
    )

    assert result["metrics"]["best_epoch"] == 2
    original = GLiClassModel.from_pretrained(base)
    heads = {
        name: tensor
        for name, tensor in original.named_parameters()
        if "encoder_model" not in name and name != "model.logit_scale"
    }
    saved = load_file(f"{result['adapter_path']}/adapter_model.safetensors")
    assert result["metrics"]["head_params"] == sum(t.numel() for t in heads.values())
    assert sorted({k.rsplit(".", 1)[0] for k in saved if "lora_" not in k}) == [
        "base_model.model.calibrator.label_norm",
        "base_model.model.calibrator.mlp.0",
        "base_model.model.calibrator.mlp.3",
        "base_model.model.calibrator.mlp.6",
        "base_model.model.calibrator.text_norm",
        "base_model.model.model.classes_projector.linear_1",
        "base_model.model.model.classes_projector.linear_2",
        "base_model.model.model.scorer.mlp.0",
        "base_model.model.model.scorer.mlp.2",
        "base_model.model.model.scorer.mlp.4",
        "base_model.model.model.text_projector.linear_1",
        "base_model.model.model.text_projector.linear_2",
    ]
    trained = ClassifierFinetuner.load(base, result["adapter_path"])
    served = trained.get_base_model().state_dict()
    calibrator = [n for n in heads if n.startswith("calibrator.")]
    assert [
        n
        for n in calibrator
        if not torch.equal(
            served[n.replace("calibrator.", "calibrator.modules_to_save.default.")],
            heads[n],
        )
    ] == calibrator


async def test_a_trained_adapter_reloads_to_identical_predictions(base, tmp_path):
    import torch

    finetuner = ClassifierFinetuner(base_model=base, output_dir=str(tmp_path / "out"))
    result = await finetuner.train(
        _examples(16, lambda i: list(LABELS.criteria)[i % 4]),
        LABELS,
        CONFIG,
        VALIDATION,
    )
    queries = ["man lifting", "music speech", "forms reports", "yellow photos"]

    in_memory = finetuner.last_model_predictions(queries)
    reloaded = ClassifierFinetuner.predict(
        base, result["adapter_path"], queries, LABELS
    )

    assert [list(p) for p in reloaded] == [list(LABELS.criteria)] * 4
    for a, b in zip(in_memory, reloaded):
        assert torch.allclose(
            torch.tensor(list(a.values())), torch.tensor(list(b.values())), atol=1e-6
        )
    stored = json.loads(
        (tmp_path / "out" / "adapter" / "router_labels.json").read_text()
    )
    assert RouterLabels.from_dict(stored) == LABELS


async def test_training_moves_the_held_label_up(base, tmp_path):
    held = ["man lifting", "people shoveling", "yellow photos"]
    before = [
        max(p, key=p.get) for p in ClassifierFinetuner.predict(base, None, held, LABELS)
    ]
    target = next(label for label in LABELS.criteria if label not in before)
    finetuner = ClassifierFinetuner(base_model=base, output_dir=str(tmp_path / "out"))

    result = await finetuner.train(
        _examples(24, lambda i: target),
        LABELS,
        {**CONFIG, "epochs": 6, "learning_rate": 5e-3, "head_learning_rate": 5e-3},
        _examples(3, lambda i: target, group="v"),
    )

    after = [
        max(p, key=p.get)
        for p in ClassifierFinetuner.predict(base, result["adapter_path"], held, LABELS)
    ]
    assert (before, target) == (["image", "image", "image"], "video")
    assert after == [target, target, target]


async def test_absent_target_modules_raise_lora_application_error(base, tmp_path):
    finetuner = ClassifierFinetuner(base_model=base, output_dir=str(tmp_path / "out"))

    with pytest.raises(LoRAApplicationError) as raised:
        await finetuner.train(
            _examples(8, lambda i: "video"),
            LABELS,
            {**CONFIG, "target_modules": ["no_such_proj"]},
            VALIDATION,
        )

    assert raised.value.target_modules == ["no_such_proj"]
    assert raised.value.base_model == base


async def test_concurrent_trainings_match_their_solo_runs(base, tmp_path):
    queries = ["man lifting", "music speech"]

    async def run(name, seed):
        finetuner = ClassifierFinetuner(
            base_model=base, output_dir=str(tmp_path / name)
        )
        result = await finetuner.train(
            VIDEO, LABELS, {**CONFIG, "seed": seed}, VIDEO_VALIDATION
        )
        assert result["metrics"]["best_epoch"] == 2
        return ClassifierFinetuner.predict(
            base, result["adapter_path"], queries, LABELS
        )

    solo_a = await run("solo_a", 13)
    solo_b = await run("solo_b", 14)
    together_a, together_b = await asyncio.gather(run("par_a", 13), run("par_b", 14))

    assert together_a == solo_a
    assert together_b == solo_b
    assert solo_a != solo_b


async def test_the_local_backend_trains_and_returns_the_saved_adapter(base, tmp_path):
    from cogniverse_finetuning.training.backend import (
        LocalTrainingBackend,
        TrainingJobConfig,
    )

    backend = LocalTrainingBackend(TrainingJobConfig())
    examples = _examples(16, lambda i: list(LABELS.criteria)[i % 4])

    result = await backend.train_classifier(
        examples, VALIDATION, LABELS, base, str(tmp_path / "out"), CONFIG
    )

    assert (result.job_id, result.adapter_path) == (
        "local",
        str(tmp_path / "out" / "adapter"),
    )
    assert sorted(p.name for p in (tmp_path / "out" / "adapter").iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "router_labels.json",
    ]
    assert [e["epoch"] for e in result.metrics["epochs"]] == [1, 2]


async def test_training_from_a_shared_adapter_starts_from_its_weights(base, tmp_path):
    from safetensors.torch import load_file

    shared = await ClassifierFinetuner(base, str(tmp_path / "shared")).train(
        _examples(16, lambda i: "video"), LABELS, CONFIG, VALIDATION
    )

    tenant = await ClassifierFinetuner(base, str(tmp_path / "tenant")).train(
        _examples(16, lambda i: "audio"),
        LABELS,
        {**CONFIG, "epochs": 0, "init_adapter_dir": shared["adapter_path"]},
        VALIDATION,
    )

    started = load_file(f"{tenant['adapter_path']}/adapter_model.safetensors")
    parent = load_file(f"{shared['adapter_path']}/adapter_model.safetensors")
    assert sorted(started) == sorted(parent)
    assert [k for k in parent if not started[k].equal(parent[k])] == []
    assert ClassifierFinetuner.predict(
        base, tenant["adapter_path"], ["man lifting", "music speech"], LABELS
    ) == ClassifierFinetuner.predict(
        base, shared["adapter_path"], ["man lifting", "music speech"], LABELS
    )


async def test_a_shared_adapter_with_other_lora_settings_is_refused(base, tmp_path):
    shared = await ClassifierFinetuner(base, str(tmp_path / "shared")).train(
        _examples(8, lambda i: "video"), LABELS, CONFIG, VALIDATION
    )

    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "tenant")).train(
            _examples(8, lambda i: "audio"),
            LABELS,
            {**CONFIG, "lora_r": 8, "init_adapter_dir": shared["adapter_path"]},
            VALIDATION,
        )

    assert str(raised.value) == (
        f"shared adapter {shared['adapter_path']} was trained with lora_r=4, "
        "lora_alpha=8, not lora_r=8, lora_alpha=8"
    )


async def test_a_shared_adapter_with_other_labels_is_refused(base, tmp_path):
    shared = await ClassifierFinetuner(base, str(tmp_path / "shared")).train(
        _examples(8, lambda i: "video"), LABELS, CONFIG, VALIDATION
    )
    other = RouterLabels(
        instruction=LABELS.instruction,
        criteria={**LABELS.criteria, "video": "Videos: moving pictures"},
    )

    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "tenant")).train(
            _examples(8, lambda i: "audio"),
            other,
            {**CONFIG, "init_adapter_dir": shared["adapter_path"]},
            VALIDATION,
        )

    assert str(raised.value) == (
        f"shared adapter {shared['adapter_path']} was trained with other router "
        "labels than this run's"
    )


def test_the_best_epoch_is_the_trained_one_with_highest_accuracy_then_lowest_loss():
    from cogniverse_finetuning.training.classifier_trainer import _best_epoch

    def rows(*scores):
        return [
            {"epoch": epoch, "accuracy": accuracy, "loss": loss}
            for epoch, (accuracy, loss) in enumerate(scores)
        ]

    assert _best_epoch(rows((0.25, 1.4), (0.5, 0.9), (0.75, 0.8), (0.5, 0.2))) == 2
    assert _best_epoch(rows((0.25, 1.4), (0.75, 0.8), (0.75, 0.6), (0.75, 0.7))) == 2
    assert _best_epoch(rows((0.25, 1.4), (0.75, 0.6), (0.5, 0.4), (0.75, 0.6))) == 1
    assert _best_epoch(rows((1.0, 0.1), (0.5, 0.5), (0.75, 0.3))) == 2
    assert _best_epoch(rows((0.9, 0.1))) == 0


async def test_the_saved_adapter_is_the_best_validation_epoch(base, tmp_path):
    """Validation labels the held queries as the base predicts them while
    training pulls them to another label, so the first epoch is the best."""
    import math

    held = ["man lifting", "people shoveling", "yellow photos"]
    validation = [
        RouterExample(
            query=query,
            label="image",
            source="annotated",
            group=f"v{i}",
            style="phrase",
            origin=f"item:v{i}",
        )
        for i, query in enumerate(held)
    ]

    result = await ClassifierFinetuner(base, str(tmp_path / "out")).train(
        _examples(24, lambda i: "video"),
        LABELS,
        {
            **CONFIG,
            "epochs": 4,
            "learning_rate": 5e-3,
            "head_learning_rate": 5e-3,
            "serving_labels": list(LABELS.criteria),
        },
        validation,
    )

    scores = result["metrics"]["validation"]
    assert [row["epoch"] for row in scores] == [0, 1, 2, 3, 4]
    losses = [row["loss"] for row in scores]
    assert losses == sorted(losses)
    assert result["metrics"]["best_epoch"] == 1
    reloaded = ClassifierFinetuner.predict(base, result["adapter_path"], held, LABELS)
    loss = -sum(math.log(p["image"]) for p in reloaded) / len(held)
    assert math.isclose(loss, scores[1]["loss"], abs_tol=1e-5)
    assert not math.isclose(loss, scores[-1]["loss"], abs_tol=1e-3)


async def test_an_empty_validation_set_is_refused(base, tmp_path):
    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "out")).train(
            _examples(8, lambda i: "video"), LABELS, CONFIG, []
        )

    assert str(raised.value) == (
        "router training needs validation examples to choose the best epoch"
    )
    assert not (tmp_path / "out").exists()


async def test_validation_labels_outside_the_criteria_are_refused(base, tmp_path):
    validation = [
        RouterExample(
            query="wiki page",
            label="wiki",
            source="annotated",
            group="v0",
            style="phrase",
            origin="item:v0",
        )
    ]

    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "out")).train(
            _examples(8, lambda i: "video"), LABELS, CONFIG, validation
        )

    assert str(raised.value) == (
        "validation examples carry labels ['wiki'] outside "
        "['video', 'image', 'audio', 'document']"
    )


async def test_validation_sharing_a_group_with_training_is_refused(base, tmp_path):
    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "out")).train(
            _examples(8, lambda i: "video"),
            LABELS,
            CONFIG,
            _examples(3, lambda i: "video") + VALIDATION,
        )

    assert str(raised.value) == (
        "validation examples share groups ['g0', 'g1', 'g2'] with the training examples"
    )


SIX = RouterLabels(instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA))


def test_a_random_label_set_holds_the_needed_labels_in_label_order():
    import random

    rng = random.Random(7)
    drawn = [random_label_set(["audio"], SIX, rng) for _ in range(400)]

    assert [s for s in drawn if "audio" not in s] == []
    assert [s for s in drawn if list(s) != [n for n in SIX.criteria if n in s]] == []
    assert sorted({len(s) for s in drawn}) == [2, 3, 4, 5, 6]
    assert random_label_set(["video", "wiki"], SIX, random.Random(3)) == (
        "video",
        "code",
        "wiki",
    )
    assert [random_label_set(["audio"], SIX, random.Random(s)) for s in (1, 2)] == [
        ("audio", "code", "wiki"),
        ("audio", "code"),
    ]


def test_holdout_label_sets_are_the_tenants_sources_or_hold_each_label():
    examples = [
        RouterExample(
            query=query,
            label=label,
            source="generated",
            group=f"g{i}",
            style="phrase",
            origin=f"item:g{i}",
        )
        for i, (query, label) in enumerate(
            [("man lifting", "video"), ("retry budget", "code"), ("the reel", "wiki")]
        )
    ]

    assert (
        holdout_label_sets(examples, SIX, ["wiki", "video", "code"], 5)
        == [("video", "code", "wiki")] * 3
    )
    assert holdout_label_sets(examples, SIX, None, 5) == [
        ("video", "image", "audio", "document", "code", "wiki"),
        ("audio", "document", "code"),
        ("document", "wiki"),
    ]


STEP = RouterLabels(
    instruction="Which agent's work does this request ask for?",
    criteria={
        "text_agent": "Analyses a text",
        "code_agent": "Writes code",
        "names_agent": "Extracts names",
        "none": "None: find items or answer from them",
    },
)


def test_a_batchs_label_set_holds_the_labels_the_router_always_asks():
    """The gateway asks a tenant's step agents and ``none``: every drawn set
    is one or more agents, then ``none``, and every such set is drawn."""
    import random

    rng = random.Random(7)

    assert {
        batch_label_set(["none"], STEP, None, ("none",), rng) for _ in range(400)
    } == {
        ("text_agent", "none"),
        ("code_agent", "none"),
        ("names_agent", "none"),
        ("text_agent", "code_agent", "none"),
        ("text_agent", "names_agent", "none"),
        ("code_agent", "names_agent", "none"),
        ("text_agent", "code_agent", "names_agent", "none"),
    }
    assert {
        batch_label_set(["code_agent"], STEP, None, ("none",), rng) for _ in range(400)
    } == {
        ("code_agent", "none"),
        ("text_agent", "code_agent", "none"),
        ("code_agent", "names_agent", "none"),
        ("text_agent", "code_agent", "names_agent", "none"),
    }
    assert batch_label_set(
        ["code_agent", "text_agent"], STEP, None, ("none",), random.Random(1)
    ) == ("text_agent", "code_agent", "none")


def test_a_batchs_label_set_is_the_tenants_labels_or_as_drawn_without_fixed_ones():
    import random

    assert batch_label_set(
        ["code_agent"], STEP, ["none", "code_agent"], ("none",), random.Random(1)
    ) == ("code_agent", "none")
    assert [
        batch_label_set(["audio"], SIX, None, (), random.Random(s)) for s in (1, 2)
    ] == [random_label_set(["audio"], SIX, random.Random(s)) for s in (1, 2)]


def test_holdout_label_sets_hold_each_label_and_the_labels_always_asked():
    examples = [
        RouterExample(
            query=query,
            label=label,
            source="generated",
            group=f"g{i}",
            style="phrase",
            origin=f"item:g{i}",
        )
        for i, (query, label) in enumerate(
            [
                ("fix the cache key bug", "code_agent"),
                ("crane clips", "none"),
                ("tone of the notes", "text_agent"),
                ("who is named in the minutes", "names_agent"),
            ]
        )
    ]

    assert holdout_label_sets(examples, STEP, None, 5, always=("none",)) == [
        ("text_agent", "code_agent", "names_agent", "none"),
        ("text_agent", "code_agent", "names_agent", "none"),
        ("text_agent", "none"),
        ("text_agent", "code_agent", "names_agent", "none"),
    ]


async def test_labels_always_asked_outside_the_labels_are_refused(tmp_path):
    example = RouterExample("crane clips", "none", "generated", "g0", "phrase", "o")
    validation = RouterExample("tide clips", "none", "generated", "g1", "phrase", "o")

    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner("no-model-is-loaded", str(tmp_path)).train(
            [example], STEP, {**CONFIG, "always_labels": ["nothing"]}, [validation]
        )

    assert str(raised.value) == (
        "labels ['nothing'] are not among "
        "['text_agent', 'code_agent', 'names_agent', 'none']"
    )


def test_a_label_subset_outside_the_labels_is_refused():
    with pytest.raises(ValueError) as raised:
        SIX.subset(["video", "notes"])

    assert str(raised.value) == (
        "labels ['notes'] are not among "
        "['video', 'image', 'audio', 'document', 'code', 'wiki']"
    )


async def test_a_tenant_run_trains_and_validates_over_its_sources(base, tmp_path):
    """Validation scored over the tenant's two sources gives the loss the saved
    adapter gives over those two, which a score over all four would not."""
    import math

    serving = ["video", "document"]
    validation = _examples(4, lambda i: serving[i % 2], group="v")

    result = await ClassifierFinetuner(base, str(tmp_path / "out")).train(
        _examples(16, lambda i: serving[i % 2]),
        LABELS,
        {**CONFIG, "serving_labels": serving},
        validation,
    )

    queries = [e.query for e in validation]
    over_sources = ClassifierFinetuner.predict_sets(
        base, result["adapter_path"], queries, [tuple(serving)] * 4, LABELS
    )
    over_all = ClassifierFinetuner.predict(
        base, result["adapter_path"], queries, LABELS
    )
    best = result["metrics"]["validation"][result["metrics"]["best_epoch"]]

    def loss(predictions):
        return -sum(math.log(p[e.label]) for p, e in zip(predictions, validation)) / 4

    assert [list(p) for p in over_sources] == [serving] * 4
    assert math.isclose(loss(over_sources), best["loss"], abs_tol=1e-5)
    assert not math.isclose(loss(over_all), best["loss"], abs_tol=1e-3)
    assert (
        best["accuracy"]
        == sum(max(p, key=p.get) == e.label for p, e in zip(over_sources, validation))
        / 4
    )


async def test_a_tenant_example_outside_its_sources_is_refused(base, tmp_path):
    with pytest.raises(ValueError) as raised:
        await ClassifierFinetuner(base, str(tmp_path / "out")).train(
            _examples(8, lambda i: ["video", "image"][i % 2]),
            LABELS,
            {**CONFIG, "serving_labels": ["video", "document"]},
            _examples(2, lambda i: "video", group="v"),
        )

    assert str(raised.value) == (
        "examples carry labels ['image'] outside ['video', 'document']"
    )
    assert not (tmp_path / "out").exists()


def test_each_query_is_scored_over_its_own_label_set(base):
    import torch

    queries = ["man lifting", "music speech", "forms reports"]
    sets = [("video", "image"), ("video", "audio", "document"), ("video", "image")]

    predictions = ClassifierFinetuner.predict_sets(base, None, queries, sets, LABELS)

    assert [tuple(p) for p in predictions] == sets
    for label_set, positions in ((sets[0], [0, 2]), (sets[1], [1])):
        alone = ClassifierFinetuner.predict(
            base, None, [queries[i] for i in positions], LABELS.subset(label_set)
        )
        for i, expected in zip(positions, alone):
            assert torch.allclose(
                torch.tensor(list(predictions[i].values())),
                torch.tensor(list(expected.values())),
                atol=1e-6,
            )
    with pytest.raises(ValueError) as raised:
        ClassifierFinetuner.predict_sets(base, None, queries, sets[:2], LABELS)
    assert str(raised.value) == "2 label sets for 3 queries"


def test_scoring_passes_the_model_sixteen_queries_at_a_time_in_query_order(base):
    """Scoring every query in one forward pass reserved 32 GiB on the GPU
    for 1,400 queries; the passes are bounded and the answers the same."""
    import torch

    from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX
    from cogniverse_finetuning.training import classifier_trainer

    queries = [
        f"{first} {second}" for first in WORDS for second in WORDS if first != second
    ][: SCORING_BATCH * 2 + 3]
    model = ClassifierFinetuner.load(base, None, "cpu")
    _, pipe = classifier_trainer._load_base_pipe(model, base, "cpu")
    passes: list = []
    hook = model.register_forward_pre_hook(
        lambda _, args, kwargs: passes.append(kwargs["input_ids"].clone()),
        with_kwargs=True,
    )
    batched = classifier_trainer._probabilities(model, pipe, queries, LABELS)
    hook.remove()

    assert SCORING_BATCH == 16
    assert [len(ids) for ids in passes] == [16, 16, 3]
    criteria = list(LABELS.criteria.values())
    for ids, start in zip(passes, (0, 16, 32)):
        wanted = pipe.prepare_inputs(
            [f"{ROUTER_QUERY_PREFIX}{q}" for q in queries[start : start + 16]],
            criteria,
            same_labels=True,
            prompt=LABELS.instruction,
        )["input_ids"]
        assert torch.equal(ids, wanted), start
    assert len({tuple(ids[0].tolist()) for ids in passes}) == 3
    alone = [
        classifier_trainer._probabilities(model, pipe, [query], LABELS)[0]
        for query in queries
    ]
    assert batched == [pytest.approx(scores, abs=1e-6) for scores in alone]
    assert [list(p) for p in batched] == [list(LABELS.criteria)] * len(queries)
