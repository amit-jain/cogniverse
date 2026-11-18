"""Router training examples: phrasing style, grouped holdout, style mix."""

import pytest

from cogniverse_finetuning.dataset.router_dataset import (
    RouterExample,
    group_split,
    router_training_split,
    style_mix,
)


def _examples() -> list[RouterExample]:
    """30 examples in 9 groups: 4 video groups of 4, 3 image groups of 3, and
    audio groups of 3 and 2."""
    rows = []
    layout = [
        ("video", "v1", 4),
        ("video", "v2", 4),
        ("video", "v3", 4),
        ("video", "v4", 4),
        ("image", "i1", 3),
        ("image", "i2", 3),
        ("image", "i3", 3),
        ("audio", "a1", 3),
        ("audio", "a2", 2),
    ]
    styles = ("phrase", "question", "description")
    for label, group, n in layout:
        for k in range(n):
            rows.append(
                RouterExample(
                    query=f"{group} query {k}",
                    label=label,
                    source="generated",
                    group=group,
                    style=styles[k % 3],
                    origin=f"item:{group}",
                )
            )
    return rows


@pytest.mark.unit
def test_group_split_never_splits_a_group():
    examples = _examples()
    assert len(examples) == 30

    train, holdout = group_split(examples, holdout_fraction=0.3, seed=13)

    train_groups = {e.group for e in train}
    holdout_groups = {e.group for e in holdout}
    assert train_groups & holdout_groups == set()
    assert len(train) + len(holdout) == 30
    assert sorted(holdout_groups) == ["a1", "i3", "v1", "v4"]
    by_label = {
        label: sum(1 for e in holdout if e.label == label)
        for label in ("video", "image", "audio")
    }
    assert by_label == {"video": 8, "image": 3, "audio": 3}


@pytest.mark.unit
def test_group_split_is_the_same_for_the_same_seed_and_differs_for_another():
    examples = _examples()

    first = group_split(examples, holdout_fraction=0.3, seed=13)
    again = group_split(list(reversed(examples)), holdout_fraction=0.3, seed=13)
    other = group_split(examples, holdout_fraction=0.3, seed=14)

    assert {e.group for e in first[1]} == {e.group for e in again[1]}
    assert {e.group for e in first[1]} != {e.group for e in other[1]}


@pytest.mark.unit
def test_a_label_with_one_group_stays_in_training():
    examples = [e for e in _examples() if e.group != "a2"]

    train, holdout = group_split(examples, holdout_fraction=0.3, seed=13)

    assert {e.group for e in train if e.label == "audio"} == {"a1"}
    assert [e for e in holdout if e.label == "audio"] == []


@pytest.mark.unit
def test_style_mix_counts_per_label_and_style():
    assert style_mix(_examples()) == {
        "audio": {"phrase": 2, "question": 2, "description": 1},
        "image": {"phrase": 3, "question": 3, "description": 3},
        "video": {"phrase": 8, "question": 4, "description": 4},
    }


def _generated() -> list[RouterExample]:
    return [
        RouterExample(
            query=f"generated query {k}",
            label="image",
            source="generated",
            group=f"g{k}",
            style="phrase",
            origin=f"item:g{k}",
        )
        for k in range(3)
    ]


@pytest.mark.unit
def test_reviewed_examples_give_the_holdout_and_validation_and_generated_ones_train():
    train, validation, holdout = router_training_split(
        _examples(),
        _generated(),
        [],
        holdout_fraction=0.3,
        validation_fraction=0.15,
        seed=13,
    )

    assert sorted({e.group for e in holdout}) == ["a1", "i3", "v1", "v4"]
    assert sorted({e.group for e in validation}) == ["i1", "v2"]
    assert sorted({e.group for e in train}) == ["a2", "g0", "g1", "g2", "i2", "v3"]
    assert (len(train), len(validation), len(holdout)) == (12, 7, 14)


@pytest.mark.unit
@pytest.mark.parametrize("position", ["generated", "open"])
def test_without_reviewed_examples_the_next_source_is_split(position):
    sources = {"generated": [], "open": []}
    sources[position] = _examples()

    train, validation, holdout = router_training_split(
        [],
        sources["generated"],
        sources["open"],
        holdout_fraction=0.3,
        validation_fraction=0.15,
        seed=13,
    )

    assert sorted({e.group for e in holdout}) == ["a1", "i3", "v1", "v4"]
    assert sorted({e.group for e in validation}) == ["i1", "v2"]
    assert sorted({e.group for e in train}) == ["a2", "i2", "v3"]
    assert (len(train), len(validation), len(holdout)) == (9, 7, 14)
