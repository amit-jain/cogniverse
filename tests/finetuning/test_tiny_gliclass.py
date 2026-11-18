"""The tiny GLiClass checkpoint runs GLiClass's own scoring and training path."""

import math

import pytest

from tests.utils.tiny_gliclass import GLICLASS_TOKENS, tiny_gliclass

INSTRUCTION = (
    "Which collection should be searched to find what this search is looking for?"
)
LABELS = [
    "Videos: recordings with motion over time, showing actions and events",
    "Photos and images: single still pictures",
    "Audio: sound recordings, music and speech, with no pictures",
    "Documents: PDFs and scanned pages such as forms and reports",
]
QUERIES = ["search: man lifting", "search: a yellow t", "search: people shoveling"]


def _scored(path):
    import torch
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline

    model = GLiClassModel.from_pretrained(str(path))
    pipe = ZeroShotClassificationPipeline(
        model,
        str(path),
        classification_type="single-label",
        device="cpu",
        progress_bar=False,
    ).pipe
    inputs = pipe.prepare_inputs(QUERIES, LABELS, same_labels=True, prompt=INSTRUCTION)
    model.eval()
    with torch.no_grad():
        logits = model(**inputs, max_num_classes=len(LABELS)).logits[:, : len(LABELS)]
    return model, pipe, inputs, logits


@pytest.mark.unit
def test_tiny_gliclass_scores_every_label_for_every_query(
    tmp_path, gliclass_loaded_from_checkpoint
):
    path = tiny_gliclass(tmp_path / "tiny")
    model, pipe, inputs, logits = _scored(path)

    label_id, sep_id, _ = pipe.tokenizer.convert_tokens_to_ids(GLICLASS_TOKENS)
    assert (model.config.class_token_index, model.config.text_token_index) == (
        label_id,
        sep_id,
    )
    per_row = [
        (row.tolist().count(label_id), row.tolist().count(sep_id))
        for row in inputs["input_ids"]
    ]
    assert per_row == [(4, 1), (4, 1), (4, 1)]
    first_tokens = pipe.tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0][:3].tolist()
    )
    assert first_tokens == ["[CLS]", "<<LABEL>>", "videos"]
    assert tuple(logits.shape) == (3, 4)
    assert all(math.isfinite(v) for v in logits.flatten().tolist())


@pytest.mark.unit
def test_a_reloaded_tiny_gliclass_scores_exactly_as_saved(
    tmp_path, gliclass_loaded_from_checkpoint
):
    import torch

    _, _, _, first = _scored(tiny_gliclass(tmp_path / "a", seed=13))
    _, _, _, again = _scored(tmp_path / "a")
    _, _, _, other_seed = _scored(tiny_gliclass(tmp_path / "b", seed=14))

    assert torch.equal(first, again)
    assert not torch.equal(first, other_seed)


@pytest.mark.unit
def test_one_cross_entropy_step_lowers_the_loss_on_its_batch(
    tmp_path, gliclass_loaded_from_checkpoint
):
    import torch

    torch.manual_seed(13)
    model, _, inputs, _ = _scored(tiny_gliclass(tmp_path / "tiny"))
    target = torch.tensor([0, 1, 0])
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    def loss():
        logits = model(**inputs, max_num_classes=len(LABELS)).logits[:, : len(LABELS)]
        return torch.nn.functional.cross_entropy(logits.float(), target)

    before = loss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad()
    before.backward()
    opt.step()
    with torch.no_grad():
        after = loss()

    assert after.item() < before.item()


def test_a_checkpoint_over_the_tiny_cap_is_refused(
    tmp_path, gliclass_loaded_from_checkpoint
):
    from gliclass import GLiClassModel

    from tests.finetuning.conftest import TINY_CHECKPOINT_MAX_BYTES
    from tests.fixtures.no_local_models import LocalModelLoadForbidden

    checkpoint = tmp_path / "served"
    checkpoint.mkdir()
    with (checkpoint / "model.safetensors").open("wb") as weights:
        weights.truncate(TINY_CHECKPOINT_MAX_BYTES + 1)

    with pytest.raises(LocalModelLoadForbidden) as caught:
        GLiClassModel.from_pretrained(str(checkpoint))

    assert str(caught.value) == (
        f"GLiClassModel.from_pretrained({str(checkpoint)!r}) would load "
        f"{TINY_CHECKPOINT_MAX_BYTES + 1} bytes of weights in-process; tests load "
        f"only checkpoints of at most {TINY_CHECKPOINT_MAX_BYTES} bytes "
        "(tests/utils/tiny_gliclass.py)"
    )
