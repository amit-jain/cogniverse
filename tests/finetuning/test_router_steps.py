"""The steps question's training examples: requests the student LM writes,
their recorded file, and the one-search queries that balance them."""

from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from cogniverse_core.common.router_vocabulary import STEPS_CRITERIA
from cogniverse_finetuning.dataset.open_router_corpus import (
    read_open_router_manifest,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.dataset.router_steps import (
    STEPS_FORMS,
    STEPS_LABELS,
    STEPS_TASKS,
    STEPS_WRITTEN,
    STEPS_WRITTEN_KINDS,
    load_written_steps,
    save_written_steps,
    several_steps_prompt,
    steps_check_prompt,
    steps_examples,
    two_part_search_prompt,
    write_router_steps,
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


def test_the_steps_labels_are_the_criteria_the_router_is_asked_with():
    assert STEPS_LABELS == tuple(STEPS_CRITERIA) == ("one", "several")
    assert STEPS_WRITTEN_KINDS == {"several": "several", "two_part": "one"}


def test_the_prompts_name_the_items_and_turn_the_task_and_form():
    assert several_steps_prompt(SNOW, DOG, 0) == (
        "Users type requests into an assistant over a library of video clips. "
        "Two things in the library are about:\n"
        "- A man shovels snow off a driveway.\n- A dog runs along the beach.\n\n"
        "Write ONE request from a user who wants a comparison of several items "
        "on that subject matter. It must need several steps of work, not a "
        "lookup of one item. Write it as a question of at most 18 words. Do "
        "not copy the two lines above. Reply with the request only, no quotes."
    )
    assert two_part_search_prompt(SNOW, ORANGES, 1) == (
        "A user wants to find two things in their library:\n"
        "- (video clips) A man shovels snow off a driveway.\n"
        "- (photos) A bowl of oranges on a kitchen table.\n\n"
        "Write ONE search request asking for both, in the user's own words, as "
        "a short instruction of at most 12 words. It is only a search for the "
        "two things: no analysis, no comparison, no summary. Reply with the "
        "request only, no quotes."
    )
    assert steps_check_prompt("compare the snow clips") == (
        "A user typed this into an assistant over their library:\n"
        "compare the snow clips\n\nWhich describes it?\n"
        f"A. {STEPS_CRITERIA['one']}\nB. {STEPS_CRITERIA['several']}\n"
        "Reply with A or B only."
    )
    turned = {
        (
            several_steps_prompt(SNOW, DOG, n).split("who wants ")[1].split(" on ")[0],
            several_steps_prompt(SNOW, DOG, n).split("Write it ")[1].split(". Do")[0],
        )
        for n in range(len(STEPS_TASKS) * len(STEPS_FORMS))
    }
    assert turned == {(task, form) for task in STEPS_TASKS for form in STEPS_FORMS}


async def test_written_requests_keep_their_first_items_group_and_a_judged_label():
    writer = _Writer(
        [
            '"Compare how the snow and beach clips are filmed."\n',
            "Rank the fruit and tractor photos by colour.",
            "find the snow clip",
            "Find the dog clip and the tractor photo.",
        ]
    )
    judge = _Writer(["B", "b.", "A"])

    written = await write_router_steps(ITEMS, writer, judge, 3, 1, seed=5)

    assert len(writer.asked) == 4
    assert [
        prompt.split("library of ")[1].split(".")[0] for prompt in writer.asked[:3]
    ] == [
        "photos",
        "video clips",
        "photos",
    ]
    assert writer.asked[3].startswith("A user wants to find two things")
    assert judge.asked == [
        steps_check_prompt("Compare how the snow and beach clips are filmed."),
        steps_check_prompt("Rank the fruit and tractor photos by colour."),
        steps_check_prompt("find the snow clip"),
    ]
    assert [(e.query, e.label, e.source, e.origin.split(":")[0]) for e in written] == [
        (
            "Compare how the snow and beach clips are filmed.",
            "several",
            "open",
            "several",
        ),
        ("Rank the fruit and tractor photos by colour.", "several", "open", "several"),
        ("Find the dog clip and the tractor photo.", "one", "open", "two_part"),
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
            "Compare the clips.\nAnd summarise them.",
            "Compare the clips",
            "compare  the CLIPS",
        ]
    )
    judge = _Writer(["B"])

    written = await write_router_steps(ITEMS, writer, judge, 4, 0, seed=5)

    assert [e.query for e in written] == ["Compare the clips"]
    assert judge.asked == [steps_check_prompt("Compare the clips")]


@pytest.mark.parametrize("failing", ["writer", "judge"])
async def test_a_failed_writer_or_judge_raises_naming_the_item(failing):
    down = ConnectionError("student LM unreachable")
    writer = _Writer([down] if failing == "writer" else ["Compare the clips"])
    judge = _Writer([down])

    with pytest.raises(RuntimeError) as raised:
        await write_router_steps([SNOW, DOG], writer, judge, 1, 0, seed=5)

    assert str(raised.value) in {
        "steps request writer failed for item videos:c1",
        "steps request writer failed for item videos:c2",
    }
    assert raised.value.__cause__ is down


def _manifest(tmp_path, *names):
    shipped = json.loads(
        (STEPS_WRITTEN.parent / "open_router_corpus.json").read_text()
    )["sources"][0]
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"sources": [{**shipped, "name": name} for name in names]})
    )
    return path


def test_written_requests_round_trip_through_their_recorded_file(tmp_path):
    rows = [
        RouterExample(
            "Compare the snow clips.",
            "several",
            "open",
            "videos:c1",
            "phrase",
            "several:videos:c1",
        ),
        RouterExample(
            "find the dog clip and the tractor photo",
            "one",
            "open",
            "images:p2",
            "description",
            "two_part:images:p2",
        ),
    ]
    path = tmp_path / "written.json"

    save_written_steps(rows, path)

    assert json.loads(path.read_text()) == [
        {
            "query": "Compare the snow clips.",
            "label": "several",
            "group": "videos:c1",
            "origin": "several:videos:c1",
        },
        {
            "query": "find the dog clip and the tractor photo",
            "label": "one",
            "group": "images:p2",
            "origin": "two_part:images:p2",
        },
    ]
    assert load_written_steps(path, _manifest(tmp_path, "videos", "images")) == rows


@pytest.mark.parametrize(
    "row, message",
    [
        (
            {"group": "podcasts:e1", "origin": "several:podcasts:e1"},
            "recorded request 'Compare the clips' comes from podcasts, which is "
            "not a source in the open router manifest",
        ),
        (
            {"label": "video"},
            "recorded request 'Compare the clips' has label 'video', not one of "
            "['one', 'several']",
        ),
        (
            {"origin": "two_part:videos:c1"},
            "recorded request 'Compare the clips' has origin "
            "'two_part:videos:c1' with label 'several'",
        ),
    ],
    ids=["unlisted-source", "source-label", "kind-of-the-other-label"],
)
def test_a_recorded_request_training_cannot_use_is_refused(tmp_path, row, message):
    path = tmp_path / "written.json"
    path.write_text(
        json.dumps(
            [
                {
                    "query": "Compare the clips",
                    "label": "several",
                    "group": "videos:c1",
                    "origin": "several:videos:c1",
                    **row,
                }
            ]
        )
    )

    with pytest.raises(ValueError) as raised:
        load_written_steps(path, _manifest(tmp_path, "videos"))

    assert str(raised.value) == message


def _written(several: int, two_part: int) -> list[RouterExample]:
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
            "phrase",
            f"two_part:videos:t{i}",
        )
        for i in range(two_part)
    ]


def _opened(per_source: dict[str, int]) -> list[RouterExample]:
    return [
        RouterExample(
            f"{source} query {i}",
            source,
            "open",
            f"{source}s:{i}",
            "phrase",
            f"acme/{source}s#{i}",
        )
        for source, count in per_source.items()
        for i in range(count)
    ]


def test_one_search_queries_are_drawn_evenly_until_the_labels_balance():
    written = _written(10, 2)
    opened = _opened({"video": 6, "audio": 6, "code": 1})

    examples = steps_examples(written, opened, seed=13)

    assert examples[:12] == written
    drawn = examples[12:]
    assert Counter(e.label for e in examples) == {"several": 10, "one": 10}
    assert Counter(e.group.split(":")[0] for e in drawn) == {
        "videos": 4,
        "audios": 3,
        "codes": 1,
    }
    by_group = {e.group: e for e in opened}
    assert [(e.query, e.source, e.style, e.origin) for e in drawn] == [
        (by_group[e.group].query, "open", "phrase", by_group[e.group].origin)
        for e in drawn
    ]
    assert len({e.group for e in drawn}) == 8
    assert steps_examples(written, opened, seed=13) == examples
    assert steps_examples(written, opened, seed=14) != examples


def test_an_open_query_a_written_request_repeats_is_not_drawn():
    written = _written(3, 0) + [
        RouterExample(
            "Video  QUERY 0", "one", "open", "videos:t0", "phrase", "two_part:videos:t0"
        )
    ]
    opened = _opened({"video": 3})

    examples = steps_examples(written, opened, seed=13)

    assert sorted(e.query for e in examples[4:]) == ["video query 1", "video query 2"]


def test_written_requests_already_balanced_draw_nothing():
    written = _written(2, 3)

    assert steps_examples(written, _opened({"video": 5}), seed=13) == written


def test_too_few_open_queries_to_balance_the_labels_raises_with_the_counts():
    with pytest.raises(ValueError) as raised:
        steps_examples(_written(10, 2), _opened({"video": 3}), seed=13)

    assert str(raised.value) == (
        "steps training has 10 several-steps requests and 5 one-search "
        "examples: the open corpus holds too few queries to balance them"
    )


RECORDED_FIELDS = ["group", "label", "origin", "query"]
RECORDED_COUNTS = {("one", "two_part"): 400, ("several", "several"): 1337}
RECORDED_MAX_WORDS = 40


def _recorded_rows():
    return json.loads(STEPS_WRITTEN.read_text())


def _steps_drift(rows):
    """What a recorded steps file breaks of what training needs from it,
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
    several_sources = {
        sources[row["group"].split(":")[0]]
        for row in rows
        if row.get("label") == "several" and row["group"].split(":")[0] in sources
    }
    if several_sources != set(sources.values()):
        drift.append(f"several-steps requests cover {sorted(several_sources)}")
    for i, row in enumerate(rows):
        if sorted(row) != RECORDED_FIELDS:
            drift.append(f"row {i} fields {sorted(row)}")
            continue
        kind, _, group = row["origin"].partition(":")
        if STEPS_WRITTEN_KINDS.get(kind) != row["label"] or group != row["group"]:
            drift.append(f"row {i} origin {row['origin']} with label {row['label']}")
        if row["group"].split(":")[0] not in sources:
            drift.append(f"row {i} group {row['group']} names no manifest source")
        words = len(row["query"].split())
        if not 1 <= words <= RECORDED_MAX_WORDS or "\n" in row["query"]:
            drift.append(f"row {i} query {row['query']!r} has {words} words")
    return drift


def test_the_recorded_requests_hold_their_pinned_shape():
    rows = _recorded_rows()

    assert len(rows) == sum(RECORDED_COUNTS.values()) == 1737
    assert _steps_drift(rows) == []
    loaded = load_written_steps()
    assert [(e.query, e.label, e.group, e.origin) for e in loaded] == [
        (row["query"], row["label"], row["group"], row["origin"]) for row in rows
    ]


def _drop_last(rows):
    return rows[:-1], [
        "label and kind counts {('one', 'two_part'): 399, ('several', 'several'): 1337}"
    ]


def _repeat_a_request(rows):
    rows[1]["query"] = f"  {rows[0]['query'].upper()} "
    return rows, [
        f"requests written twice {[' '.join(rows[0]['query'].split()).casefold()]}"
    ]


def _extra_field(rows):
    rows[0]["kind"] = "written_several"
    return rows, [f"row 0 fields {sorted([*RECORDED_FIELDS, 'kind'])}"]


def _label_of_the_other_kind(rows):
    rows[0]["label"] = "one"
    return rows, [
        "label and kind counts {('one', 'several'): 1, ('one', 'two_part'): 400, "
        "('several', 'several'): 1336}",
        f"row 0 origin {rows[0]['origin']} with label one",
    ]


def _origin_of_another_group(rows):
    rows[0]["origin"] = "several:cosqa:other"
    return rows, ["row 0 origin several:cosqa:other with label several"]


def _unlisted_source(rows):
    rows[0]["group"] = "podcasts:e1"
    rows[0]["origin"] = "several:podcasts:e1"
    return rows, ["row 0 group podcasts:e1 names no manifest source"]


def _many_line_request(rows):
    rows[0]["query"] = "compare the clips\nthen summarise"
    return rows, ["row 0 query 'compare the clips\\nthen summarise' has 5 words"]


def _one_source_left(rows):
    kept = [r for r in rows if r["label"] == "one" or r["group"].startswith("cosqa:")]
    several = sum(1 for r in kept if r["label"] == "several")
    return kept, [
        f"label and kind counts {{('one', 'two_part'): 400, ('several', 'several'): {several}}}",
        "several-steps requests cover ['code']",
    ]


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_last,
        _repeat_a_request,
        _extra_field,
        _label_of_the_other_kind,
        _origin_of_another_group,
        _unlisted_source,
        _many_line_request,
        _one_source_left,
    ],
)
def test_each_recorded_request_pin_fires_on_a_mutated_copy(mutate):
    rows, expected = mutate(copy.deepcopy(_recorded_rows()))

    assert _steps_drift(rows) == expected
