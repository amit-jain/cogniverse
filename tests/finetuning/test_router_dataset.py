"""Router training examples: phrasing style, grouped holdout, style mix, and
the gate questions a shared router run promotes on."""

import json
from pathlib import Path

import pytest

from cogniverse_finetuning.dataset.router_dataset import (
    GateQuestion,
    RouterExample,
    group_split,
    read_router_gate,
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


def _gate_file(tmp_path: Path, rows) -> Path:
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"questions": rows}))
    return path


@pytest.mark.unit
def test_the_gate_questions_load_in_file_order(tmp_path):
    path = _gate_file(
        tmp_path,
        [
            {"source": "wiki", "query": "who owns the winter reel"},
            {"source": "code", "query": "where is the retry budget set"},
            {"source": "video", "query": "dog catching a frisbee on a beach"},
        ],
    )

    assert read_router_gate(path) == [
        GateQuestion(query="who owns the winter reel", source="wiki"),
        GateQuestion(query="where is the retry budget set", source="code"),
        GateQuestion(query="dog catching a frisbee on a beach", source="video"),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "content, cause",
    [(None, FileNotFoundError), ("{not json", json.JSONDecodeError)],
    ids=["missing", "not-json"],
)
def test_an_unreadable_gate_file_raises_naming_it(tmp_path, content, cause):
    path = tmp_path / "gate.json"
    if content is not None:
        path.write_text(content)

    with pytest.raises(ValueError) as raised:
        read_router_gate(path)

    assert str(raised.value) == f"router gate questions {path} could not be read"
    assert type(raised.value.__cause__) is cause


@pytest.mark.unit
@pytest.mark.parametrize(
    "document, message",
    [
        ({"questions": []}, "has no questions"),
        ([{"source": "video", "query": "a"}], 'is not {"questions": [...]}'),
        (
            {"questions": [{"source": "video", "query": "a", "kind": "single"}]},
            "question 0 has keys ['kind', 'query', 'source'], not ['query', 'source']",
        ),
        (
            {"questions": [{"source": "text", "query": "a page about cats"}]},
            "question 0 has source 'text', not one of "
            "['video', 'image', 'audio', 'document', 'code', 'wiki']",
        ),
        (
            {"questions": [{"source": "video", "query": "  "}]},
            "question 0 has no query text",
        ),
        (
            {
                "questions": [
                    {"source": "video", "query": "Dog on a beach"},
                    {"source": "image", "query": "a cat"},
                    {"source": "image", "query": " dog on a  beach"},
                ]
            },
            "question 2 repeats question 0",
        ),
    ],
    ids=["empty", "not-an-object", "other-keys", "unknown-source", "blank", "repeat"],
)
def test_a_malformed_gate_file_is_refused_naming_the_question(
    tmp_path, document, message
):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError) as raised:
        read_router_gate(path)

    assert str(raised.value) == f"router gate questions {path} {message}"


REALISTIC_SET = Path(__file__).resolve().parents[1] / "e2e/data/query_path/queries.json"


def _words(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in text).split()).casefold()


def _shared_with(questions, rows) -> list[str]:
    """Gate questions whose words, ignoring case and punctuation, are a
    query of ``rows``."""
    realistic = {_words(row["query"]) for row in rows}
    return [q.query for q in questions if _words(q.query) in realistic]


@pytest.mark.unit
def test_the_shipped_gate_holds_twenty_questions_of_every_router_source():
    from collections import Counter

    from cogniverse_core.common.router_vocabulary import ROUTER_CRITERIA

    questions = read_router_gate()

    assert len(questions) == 120
    assert Counter(q.source for q in questions) == dict.fromkeys(ROUTER_CRITERIA, 20)


@pytest.mark.unit
def test_the_shipped_gate_shares_no_question_with_the_realistic_set():
    rows = json.loads(REALISTIC_SET.read_text())

    assert len(rows) == 565
    assert _shared_with(read_router_gate(), rows) == []


@pytest.mark.unit
def test_a_realistic_query_in_other_case_and_punctuation_counts_as_shared():
    rows = [{"query": "how do I check whether serving is paused"}]
    questions = [
        GateQuestion(
            query="How do I check whether serving is paused?", source="document"
        ),
        GateQuestion(query="how do I check whether serving is up", source="document"),
    ]

    assert _shared_with(questions, rows) == [
        "How do I check whether serving is paused?"
    ]


@pytest.mark.unit
def test_steps_gate_questions_come_back_in_file_order(tmp_path):
    from cogniverse_finetuning.dataset.router_dataset import (
        StepsGateQuestion,
        read_steps_gate,
    )

    path = tmp_path / "gate.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {"steps": "several", "query": "compare the two snow clips"},
                    {"query": "photo of a red tractor", "steps": "one"},
                ]
            }
        )
    )

    assert read_steps_gate(path) == [
        StepsGateQuestion(query="compare the two snow clips", steps="several"),
        StepsGateQuestion(query="photo of a red tractor", steps="one"),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "document, message",
    [
        ({"questions": []}, "has no questions"),
        (
            {"questions": [{"source": "video", "query": "a"}]},
            "question 0 has keys ['query', 'source'], not ['query', 'steps']",
        ),
        (
            {"questions": [{"steps": "two", "query": "find both clips"}]},
            "question 0 has steps 'two', not one of ['one', 'several']",
        ),
        (
            {
                "questions": [
                    {"steps": "one", "query": "Dog on a beach"},
                    {"steps": "several", "query": "dog  on a BEACH"},
                ]
            },
            "question 1 repeats question 0",
        ),
    ],
    ids=["empty", "source-question", "unknown-label", "repeat"],
)
def test_a_malformed_steps_gate_file_raises_naming_the_question(
    tmp_path, document, message
):
    from cogniverse_finetuning.dataset.router_dataset import read_steps_gate

    path = tmp_path / "gate.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError) as raised:
        read_steps_gate(path)

    assert str(raised.value) == f"steps gate questions {path} {message}"


@pytest.mark.unit
def test_an_unreadable_steps_gate_file_raises_naming_it(tmp_path):
    from cogniverse_finetuning.dataset.router_dataset import read_steps_gate

    path = tmp_path / "missing.json"

    with pytest.raises(ValueError) as raised:
        read_steps_gate(path)

    assert str(raised.value) == f"steps gate questions {path} could not be read"
    assert type(raised.value.__cause__) is FileNotFoundError


@pytest.mark.unit
def test_the_shipped_steps_gate_holds_twenty_questions_of_each_label_seen_nowhere_else():
    from collections import Counter

    from cogniverse_finetuning.dataset.router_dataset import read_steps_gate
    from cogniverse_finetuning.dataset.router_steps import load_written_steps

    questions = read_steps_gate()

    assert Counter(q.steps for q in questions) == {"one": 20, "several": 20}
    assert _shared_with(questions, json.loads(REALISTIC_SET.read_text())) == []
    written = [{"query": e.query} for e in load_written_steps()]
    assert _shared_with(questions, written) == []


@pytest.mark.unit
def test_wants_gate_questions_come_back_in_file_order(tmp_path):
    from cogniverse_finetuning.dataset.router_dataset import (
        WantsGateQuestion,
        read_wants_gate,
    )

    path = tmp_path / "gate.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {"wants": "answer", "query": "who signed the lease"},
                    {"query": "photo of a red tractor", "wants": "items"},
                ]
            }
        )
    )

    assert read_wants_gate(path) == [
        WantsGateQuestion(query="who signed the lease", wants="answer"),
        WantsGateQuestion(query="photo of a red tractor", wants="items"),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "document, message",
    [
        (
            {"questions": [{"steps": "one", "query": "a"}]},
            "question 0 has keys ['query', 'steps'], not ['query', 'wants']",
        ),
        (
            {"questions": [{"wants": "list", "query": "find both clips"}]},
            "question 0 has wants 'list', not one of ['answer', 'items']",
        ),
    ],
    ids=["steps-question", "unknown-label"],
)
def test_a_malformed_wants_gate_file_raises_naming_the_question(
    tmp_path, document, message
):
    from cogniverse_finetuning.dataset.router_dataset import read_wants_gate

    path = tmp_path / "gate.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError) as raised:
        read_wants_gate(path)

    assert str(raised.value) == f"wants gate questions {path} {message}"


@pytest.mark.unit
def test_an_unreadable_wants_gate_file_raises_naming_it(tmp_path):
    from cogniverse_finetuning.dataset.router_dataset import read_wants_gate

    path = tmp_path / "missing.json"

    with pytest.raises(ValueError) as raised:
        read_wants_gate(path)

    assert str(raised.value) == f"wants gate questions {path} could not be read"
    assert type(raised.value.__cause__) is FileNotFoundError


@pytest.mark.unit
def test_the_shipped_wants_gate_holds_thirty_questions_of_each_label_seen_nowhere_else():
    from collections import Counter

    from cogniverse_finetuning.dataset.router_dataset import read_wants_gate
    from cogniverse_finetuning.dataset.router_steps import load_written_steps
    from cogniverse_finetuning.dataset.router_wants import load_written_wants

    questions = read_wants_gate()

    assert Counter(q.wants for q in questions) == {"answer": 30, "items": 30}
    assert _shared_with(questions, json.loads(REALISTIC_SET.read_text())) == []
    trained_on = [
        {"query": e.query} for e in [*load_written_wants(), *load_written_steps()]
    ]
    assert _shared_with(questions, trained_on) == []
