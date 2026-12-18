"""The wants question's training examples: requests the student LM writes,
their recorded file, and the recorded steps requests and open-corpus queries
training puts beside them."""

from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from cogniverse_core.common.router_vocabulary import WANTS_CRITERIA
from cogniverse_finetuning.dataset.open_router_corpus import (
    read_open_router_manifest,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.dataset.router_wants import (
    WANTS_FIND_AND_TELL_FORMS,
    WANTS_LABELS,
    WANTS_QUESTION_FORMS,
    WANTS_WRITTEN,
    WANTS_WRITTEN_KINDS,
    find_and_tell_prompt,
    load_written_wants,
    question_prompt,
    save_written_wants,
    two_question_prompt,
    wants_check_prompt,
    wants_examples,
    write_router_wants,
)

pytestmark = pytest.mark.unit


def _item(label: str, name: str, query: str) -> RouterExample:
    return RouterExample(
        query=query,
        label=label,
        source="open",
        group=f"{label}s:{name}",
        style="description",
        origin=f"acme/{label}s@0123456789ab:data.parquet#{name}",
    )


SNOW = _item("video", "c1", "A man shovels snow off a driveway.")
DOG = _item("video", "c2", "A dog runs along the beach.")
ORANGES = _item("image", "p1", "A bowl of oranges on a kitchen table.")
TRACTOR = _item("image", "p2", "A red tractor in a wheat field.")
ITEMS = [SNOW, DOG, ORANGES, TRACTOR]


class _Writer:
    """Answers each prompt with the next reply and records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.asked: list[str] = []

    async def __call__(self, prompt):
        self.asked.append(prompt)
        reply = self.replies[len(self.asked) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_the_wants_labels_are_the_criteria_the_router_is_asked_with():
    assert WANTS_LABELS == tuple(WANTS_CRITERIA) == ("answer", "items")
    assert WANTS_WRITTEN_KINDS == ("question", "two_question", "find_and_tell")


def test_the_prompts_name_the_items_and_turn_the_form():
    assert question_prompt(SNOW, 0) == (
        "Users type requests into an assistant over a library of video clips. "
        "One thing in the library is about:\n"
        "- A man shovels snow off a driveway.\n\n"
        "Write ONE request from a user who wants to be TOLD a fact about that "
        "subject matter (what, who, why, how, when, where, how many, whether): "
        "they want the answer in words, not the item shown to them. Write it "
        "as a question of at most 14 words. Do not copy the line above. Reply "
        "with the request only, no quotes."
    )
    assert two_question_prompt(SNOW, ORANGES, 1) == (
        "Users type requests into an assistant over their library. Two things "
        "in it are about:\n"
        "- (video clips) A man shovels snow off a driveway.\n"
        "- (photos) A bowl of oranges on a kitchen table.\n\n"
        "Write ONE request from a user who wants to be TOLD two facts, one "
        "about each (what, who, why, how, when, where, how many, whether): "
        "they want the answers in words, not the items shown to them. Write it "
        "as a casual chat message of at most 18 words. Do not copy the lines "
        "above. Reply with the request only, no quotes."
    )
    assert find_and_tell_prompt(TRACTOR, 2) == (
        "Users type requests into an assistant over a library of photos. One "
        "thing in the library is about:\n"
        "- A red tractor in a wheat field.\n\n"
        "Write ONE request from a user who wants BOTH: the item found or shown "
        "(find, show, give me, pull up), AND to be told or explained something "
        "about it (why, who, when, what was decided, what it means) in the "
        "same request. Write it as a terse lowercase line of at most 12 words. "
        "Do not copy the line above. Reply with the request only, no quotes."
    )
    assert wants_check_prompt("who shovels the snow") == (
        "A user typed this into an assistant over their library:\n"
        "who shovels the snow\n\nWhich describes it?\n"
        f"A. {WANTS_CRITERIA['answer']}\nB. {WANTS_CRITERIA['items']}\n"
        "Reply with A or B only."
    )
    assert [
        question_prompt(SNOW, n).split("Write it ")[1].split(". Do")[0]
        for n in range(len(WANTS_QUESTION_FORMS) + 1)
    ] == [*WANTS_QUESTION_FORMS, WANTS_QUESTION_FORMS[0]]
    assert [
        find_and_tell_prompt(SNOW, n).split("Write it ")[1].split(". Do")[0]
        for n in range(len(WANTS_FIND_AND_TELL_FORMS) + 1)
    ] == [*WANTS_FIND_AND_TELL_FORMS, WANTS_FIND_AND_TELL_FORMS[0]]


async def test_written_requests_keep_their_first_items_group_when_judged_a_question():
    writer = _Writer(
        [
            '"Who is shovelling the snow?"\n',
            "what fruit is in the bowl",
            "the snow clip",
            "What is on the beach and what colour is the tractor?",
            "Show me the tractor photo and tell me where it was taken.",
        ]
    )
    judge = _Writer(["A", "a.", "B", "A", "A"])

    written = await write_router_wants(ITEMS, writer, judge, 3, 1, 1, seed=5)

    assert len(writer.asked) == 5
    assert [
        prompt.split("library of ")[1].split(".")[0] for prompt in writer.asked[:3]
    ] == ["photos", "video clips", "photos"]
    assert writer.asked[3].startswith(
        "Users type requests into an assistant over their library. Two things"
    )
    assert "who wants BOTH" in writer.asked[4]
    assert judge.asked == [
        wants_check_prompt("Who is shovelling the snow?"),
        wants_check_prompt("what fruit is in the bowl"),
        wants_check_prompt("the snow clip"),
        wants_check_prompt("What is on the beach and what colour is the tractor?"),
        wants_check_prompt("Show me the tractor photo and tell me where it was taken."),
    ]
    assert [
        (e.query, e.label, e.source, e.style, e.origin.split(":")[0]) for e in written
    ] == [
        ("Who is shovelling the snow?", "answer", "open", "question", "question"),
        ("what fruit is in the bowl", "answer", "open", "question", "question"),
        (
            "What is on the beach and what colour is the tractor?",
            "answer",
            "open",
            "question",
            "two_question",
        ),
        (
            "Show me the tractor photo and tell me where it was taken.",
            "answer",
            "open",
            "description",
            "find_and_tell",
        ),
    ]
    groups = {item.group for item in ITEMS}
    assert all(
        e.group in groups and e.origin == f"{e.origin.split(':')[0]}:{e.group}"
        for e in written
    )
    assert [e.group.split(":")[0] for e in written[:2]] == ["images", "videos"]


async def test_an_empty_many_line_or_repeated_reply_is_dropped_unjudged():
    writer = _Writer(
        [
            "",
            "Who shovels?\nAnd why?",
            "Who shovels the snow",
            "who  shovels the SNOW",
        ]
    )
    judge = _Writer(["A"])

    written = await write_router_wants(ITEMS, writer, judge, 4, 0, 0, seed=5)

    assert [e.query for e in written] == ["Who shovels the snow"]
    assert judge.asked == [wants_check_prompt("Who shovels the snow")]


@pytest.mark.parametrize("failing", ["writer", "judge"])
async def test_a_failed_writer_or_judge_raises_naming_the_item(failing):
    down = ConnectionError("student LM unreachable")
    writer = _Writer([down] if failing == "writer" else ["Who shovels the snow"])
    judge = _Writer([down])

    with pytest.raises(RuntimeError) as raised:
        await write_router_wants([SNOW, DOG], writer, judge, 1, 0, 0, seed=5)

    assert str(raised.value) in {
        "wants request writer failed for item videos:c1",
        "wants request writer failed for item videos:c2",
    }
    assert raised.value.__cause__ is down


def _manifest(tmp_path, *names):
    shipped = json.loads(
        (WANTS_WRITTEN.parent / "open_router_corpus.json").read_text()
    )["sources"][0]
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"sources": [{**shipped, "name": name} for name in names]})
    )
    return path


def test_written_requests_round_trip_through_their_recorded_file(tmp_path):
    rows = [
        RouterExample(
            "Who shovels the snow?",
            "answer",
            "open",
            "videos:c1",
            "question",
            "question:videos:c1",
        ),
        RouterExample(
            "show me the tractor photo and say where it was taken",
            "answer",
            "open",
            "images:p2",
            "description",
            "find_and_tell:images:p2",
        ),
    ]
    path = tmp_path / "written.json"

    save_written_wants(rows, path)

    assert json.loads(path.read_text()) == [
        {
            "query": "Who shovels the snow?",
            "label": "answer",
            "group": "videos:c1",
            "origin": "question:videos:c1",
        },
        {
            "query": "show me the tractor photo and say where it was taken",
            "label": "answer",
            "group": "images:p2",
            "origin": "find_and_tell:images:p2",
        },
    ]
    assert load_written_wants(path, _manifest(tmp_path, "videos", "images")) == rows


@pytest.mark.parametrize(
    "row, message",
    [
        (
            {"group": "podcasts:e1", "origin": "question:podcasts:e1"},
            "recorded request 'Who shovels' comes from podcasts, which is not a "
            "source in the open router manifest",
        ),
        (
            {"label": "items"},
            "recorded request 'Who shovels' has label 'items', not 'answer'",
        ),
        (
            {"origin": "two_part:videos:c1"},
            "recorded request 'Who shovels' has origin 'two_part:videos:c1', not "
            "one of the kinds ['question', 'two_question', 'find_and_tell']",
        ),
    ],
    ids=["unlisted-source", "items-label", "kind-of-a-steps-request"],
)
def test_a_recorded_request_training_cannot_use_is_refused(tmp_path, row, message):
    path = tmp_path / "written.json"
    path.write_text(
        json.dumps(
            [
                {
                    "query": "Who shovels",
                    "label": "answer",
                    "group": "videos:c1",
                    "origin": "question:videos:c1",
                    **row,
                }
            ]
        )
    )

    with pytest.raises(ValueError) as raised:
        load_written_wants(path, _manifest(tmp_path, "videos"))

    assert str(raised.value) == message


def _written(count: int) -> list[RouterExample]:
    return [
        RouterExample(
            f"who is in clip {i}",
            "answer",
            "open",
            f"videos:q{i}",
            "question",
            f"question:videos:q{i}",
        )
        for i in range(count)
    ]


def _steps(several: int, two_part: int) -> list[RouterExample]:
    return [
        RouterExample(
            f"compare clips {i}",
            "several",
            "open",
            f"videos:s{i}",
            "phrase",
            f"several:videos:s{i}",
        )
        for i in range(several)
    ] + [
        RouterExample(
            f"find clip {i} and photo {i}",
            "one",
            "open",
            f"videos:t{i}",
            "description",
            f"two_part:videos:t{i}",
        )
        for i in range(two_part)
    ]


def _opened(questions: dict[str, int], others: dict[str, int]) -> list[RouterExample]:
    return [
        RouterExample(
            f"what is {source} {i}" if style == "question" else f"{source} query {i}",
            source,
            "open",
            f"{source}s:{style}{i}",
            style,
            f"acme/{source}s#{style}{i}",
        )
        for style, per_source in (("question", questions), ("phrase", others))
        for source, count in per_source.items()
        for i in range(count)
    ]


def test_answers_and_items_are_put_together_until_the_labels_balance():
    written = _written(3)
    steps = _steps(5, 2)
    opened = _opened({"video": 2, "code": 3}, {"video": 6, "audio": 6})

    examples = wants_examples(written, steps, opened, 4, 3, seed=13)

    assert Counter(e.label for e in examples) == {"answer": 10, "items": 10}
    assert examples[:3] == written
    several = examples[3:7]
    assert {(e.label, e.origin.split(":")[0]) for e in several} == {
        ("answer", "several")
    }
    assert len({e.query for e in several} & {e.query for e in steps[:5]}) == 4
    questions = examples[7:10]
    assert [(e.label, e.style) for e in questions] == [("answer", "question")] * 3
    assert Counter(e.group.split(":")[0] for e in questions) == {
        "videos": 2,
        "codes": 1,
    }
    assert [(e.query, e.label, e.origin) for e in examples[10:12]] == [
        (e.query, "items", e.origin) for e in steps[5:]
    ]
    drawn = examples[12:]
    assert [(e.label, e.style) for e in drawn] == [("items", "phrase")] * 8
    assert Counter(e.group.split(":")[0] for e in drawn) == {"videos": 4, "audios": 4}
    by_group = {e.group: e for e in opened}
    assert [(e.query, e.source, e.origin) for e in [*questions, *drawn]] == [
        (by_group[e.group].query, "open", by_group[e.group].origin)
        for e in [*questions, *drawn]
    ]
    assert wants_examples(written, steps, opened, 4, 3, seed=13) == examples
    assert wants_examples(written, steps, opened, 4, 3, seed=14) != examples


def test_a_request_another_one_repeats_is_taken_once():
    written = _written(2)
    steps = [
        RouterExample(
            "Who is in  CLIP 0", "several", "open", "videos:s0", "phrase", "several:x"
        ),
        *_steps(2, 0),
        RouterExample(
            "video QUERY 0", "one", "open", "videos:t0", "phrase", "two_part:x"
        ),
    ]
    opened = _opened({}, {"video": 4})

    examples = wants_examples(written, steps, opened, 2, 0, seed=13)

    assert sorted(e.query for e in examples if e.label == "answer") == [
        "compare clips 0",
        "compare clips 1",
        "who is in clip 0",
        "who is in clip 1",
    ]
    assert sorted(e.query for e in examples if e.label == "items") == [
        "video QUERY 0",
        "video query 1",
        "video query 2",
        "video query 3",
    ]


@pytest.mark.parametrize(
    "several, questions, others, message",
    [
        (
            6,
            0,
            9,
            "wants training needs 6 several-steps requests, the recorded steps "
            "requests hold 5",
        ),
        (
            2,
            4,
            9,
            "wants training needs 4 open-corpus questions, the open corpus holds 3",
        ),
        (
            5,
            3,
            4,
            "wants training has 11 requests for an answer and 6 items to find: "
            "the open corpus holds too few queries to balance them",
        ),
    ],
    ids=["several-steps", "open-questions", "open-items"],
)
def test_too_few_requests_to_put_together_raises_with_the_counts(
    several, questions, others, message
):
    with pytest.raises(ValueError) as raised:
        wants_examples(
            _written(3),
            _steps(5, 2),
            _opened({"video": 3}, {"video": others}),
            several,
            questions,
            seed=13,
        )

    assert str(raised.value) == message


RECORDED_FIELDS = ["group", "label", "origin", "query"]
RECORDED_COUNTS = {
    ("answer", "find_and_tell"): 428,
    ("answer", "question"): 772,
    ("answer", "two_question"): 431,
}
RECORDED_MAX_WORDS = 40


def _recorded_rows():
    return json.loads(WANTS_WRITTEN.read_text())


def _wants_drift(rows):
    """What a recorded wants file breaks of what training needs from it,
    checked against the shipped manifest and the writer's own rules."""
    sources = {s.name: s.label for s in read_open_router_manifest()}
    drift = []
    counts = dict(
        sorted(
            Counter(
                (row.get("label"), str(row.get("origin", "")).split(":")[0])
                for row in rows
            ).items()
        )
    )
    if counts != RECORDED_COUNTS:
        drift.append(f"label and kind counts {counts}")
    written = Counter(" ".join(row.get("query", "").split()).casefold() for row in rows)
    again = sorted(q for q, n in written.items() if n > 1)
    if again:
        drift.append(f"requests written twice {again}")
    for kind in WANTS_WRITTEN_KINDS:
        covered = {
            sources[row["group"].split(":")[0]]
            for row in rows
            if str(row.get("origin", "")).split(":")[0] == kind
            and row["group"].split(":")[0] in sources
        }
        if covered != set(sources.values()):
            drift.append(f"{kind} requests cover {sorted(covered)}")
    for i, row in enumerate(rows):
        if sorted(row) != RECORDED_FIELDS:
            drift.append(f"row {i} fields {sorted(row)}")
            continue
        kind, _, group = row["origin"].partition(":")
        if (
            kind not in WANTS_WRITTEN_KINDS
            or row["label"] != "answer"
            or group != row["group"]
        ):
            drift.append(f"row {i} origin {row['origin']} with label {row['label']}")
        if row["group"].split(":")[0] not in sources:
            drift.append(f"row {i} group {row['group']} names no manifest source")
        words = len(row["query"].split())
        if not 1 <= words <= RECORDED_MAX_WORDS or "\n" in row["query"]:
            drift.append(f"row {i} query {row['query']!r} has {words} words")
    return drift


def test_the_recorded_requests_hold_their_pinned_shape():
    rows = _recorded_rows()

    assert len(rows) == sum(RECORDED_COUNTS.values()) == 1631
    assert _wants_drift(rows) == []
    loaded = load_written_wants()
    assert [(e.query, e.label, e.group, e.origin) for e in loaded] == [
        (row["query"], row["label"], row["group"], row["origin"]) for row in rows
    ]


def _drop_last(rows):
    return rows[:-1], [
        "label and kind counts {('answer', 'find_and_tell'): 427, "
        "('answer', 'question'): 772, ('answer', 'two_question'): 431}"
    ]


def _repeat_a_request(rows):
    rows[1]["query"] = f"  {rows[0]['query'].upper()} "
    return rows, [
        f"requests written twice {[' '.join(rows[0]['query'].split()).casefold()]}"
    ]


def _extra_field(rows):
    rows[0]["style"] = "question"
    return rows, [f"row 0 fields {sorted([*RECORDED_FIELDS, 'style'])}"]


def _items_label(rows):
    rows[0]["label"] = "items"
    return rows, [
        "label and kind counts {('answer', 'find_and_tell'): 428, "
        "('answer', 'question'): 771, ('answer', 'two_question'): 431, "
        "('items', 'question'): 1}",
        f"row 0 origin {rows[0]['origin']} with label items",
    ]


def _kind_of_a_steps_request(rows):
    group = rows[0]["group"]
    rows[0]["origin"] = f"several:{group}"
    return rows, [
        "label and kind counts {('answer', 'find_and_tell'): 428, "
        "('answer', 'question'): 771, ('answer', 'several'): 1, "
        "('answer', 'two_question'): 431}",
        f"row 0 origin several:{group} with label answer",
    ]


def _origin_of_another_group(rows):
    rows[0]["origin"] = "question:cosqa:other"
    return rows, ["row 0 origin question:cosqa:other with label answer"]


def _unlisted_source(rows):
    rows[0]["group"] = "podcasts:e1"
    rows[0]["origin"] = "question:podcasts:e1"
    return rows, ["row 0 group podcasts:e1 names no manifest source"]


def _many_line_request(rows):
    rows[0]["query"] = "who shovels\nand why"
    return rows, ["row 0 query 'who shovels\\nand why' has 4 words"]


def _one_source_left(rows):
    kept = [
        r
        for r in rows
        if not r["origin"].startswith("find_and_tell:")
        or r["group"].startswith("cosqa:")
    ]
    left = sum(1 for r in kept if r["origin"].startswith("find_and_tell:"))
    return kept, [
        f"label and kind counts {{('answer', 'find_and_tell'): {left}, "
        "('answer', 'question'): 772, ('answer', 'two_question'): 431}",
        "find_and_tell requests cover ['code']",
    ]


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_last,
        _repeat_a_request,
        _extra_field,
        _items_label,
        _kind_of_a_steps_request,
        _origin_of_another_group,
        _unlisted_source,
        _many_line_request,
        _one_source_left,
    ],
)
def test_each_recorded_request_pin_fires_on_a_mutated_copy(mutate):
    rows, expected = mutate(copy.deepcopy(_recorded_rows()))

    assert _wants_drift(rows) == expected
