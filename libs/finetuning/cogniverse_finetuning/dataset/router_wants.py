"""Training examples for the router's wants question: does a query ask to be
told something, or describe an item to find. Requests the student LM wrote
about open-corpus items are recorded and replayed as requests for an answer,
beside the recorded several-steps requests and the open corpus's questions;
the recorded two-part searches and the open corpus's other queries are the
items to find."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, get_args

from cogniverse_core.common.router_vocabulary import (
    WANTS_CRITERIA,
    RouterWants,
    query_style,
)
from cogniverse_finetuning.dataset.open_router_corpus import (
    PhraseWriter,
    read_open_router_manifest,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.dataset.router_steps import (
    STEPS_LIBRARY,
    draw_open_queries,
    text_key,
)

logger = logging.getLogger(__name__)

WANTS_WRITTEN = Path(__file__).with_name("router_wants_written.json")
WANTS_LABELS: tuple[RouterWants, ...] = get_args(RouterWants)
# The kinds of written request; each asks for an answer.
WANTS_WRITTEN_KINDS = ("question", "two_question", "find_and_tell")
WANTS_QUESTION_FORMS = (
    "as a question of at most 14 words",
    "as a casual chat message of at most 18 words",
    "as a terse lowercase line of at most 9 words with no question mark",
    "as a polite request of at most 18 words that begins with a verb such as "
    "tell, explain or describe",
    "as a question of at most 22 words",
    "in under ten words",
)
WANTS_FIND_AND_TELL_FORMS = (
    "as an instruction of at most 18 words",
    "as a casual chat message of at most 20 words",
    "as a terse lowercase line of at most 12 words",
    "as a polite request of at most 22 words",
    "in under twelve words",
)


def question_prompt(item: RouterExample, position: int) -> str:
    """The request for one question about an item. The form turns with
    ``position``."""
    form = WANTS_QUESTION_FORMS[position % len(WANTS_QUESTION_FORMS)]
    return (
        "Users type requests into an assistant over a library of "
        f"{STEPS_LIBRARY[item.label]}. One thing in the library is about:\n"
        f"- {item.query}\n\n"
        "Write ONE request from a user who wants to be TOLD a fact about that "
        "subject matter (what, who, why, how, when, where, how many, whether): "
        "they want the answer in words, not the item shown to them. "
        f"Write it {form}. Do not copy the line above. Reply with the request "
        "only, no quotes."
    )


def two_question_prompt(
    first: RouterExample, second: RouterExample, position: int
) -> str:
    """The request for one question about two items. The form turns with
    ``position``."""
    form = WANTS_QUESTION_FORMS[position % len(WANTS_QUESTION_FORMS)]
    return (
        "Users type requests into an assistant over their library. Two things "
        "in it are about:\n"
        f"- ({STEPS_LIBRARY[first.label]}) {first.query}\n"
        f"- ({STEPS_LIBRARY[second.label]}) {second.query}\n\n"
        "Write ONE request from a user who wants to be TOLD two facts, one "
        "about each (what, who, why, how, when, where, how many, whether): "
        "they want the answers in words, not the items shown to them. "
        f"Write it {form}. Do not copy the lines above. Reply with the request "
        "only, no quotes."
    )


def find_and_tell_prompt(item: RouterExample, position: int) -> str:
    """The request for one request that asks for an item and to be told
    something about it. The form turns with ``position``."""
    form = WANTS_FIND_AND_TELL_FORMS[position % len(WANTS_FIND_AND_TELL_FORMS)]
    return (
        "Users type requests into an assistant over a library of "
        f"{STEPS_LIBRARY[item.label]}. One thing in the library is about:\n"
        f"- {item.query}\n\n"
        "Write ONE request from a user who wants BOTH: the item found or shown "
        "(find, show, give me, pull up), AND to be told or explained something "
        "about it (why, who, when, what was decided, what it means) in the "
        f"same request. Write it {form}. Do not copy the line above. Reply "
        "with the request only, no quotes."
    )


def wants_check_prompt(query: str) -> str:
    """The question whose answer keeps or drops a written request: ``A``
    keeps it."""
    return (
        f"A user typed this into an assistant over their library:\n{query}\n\n"
        f"Which describes it?\nA. {WANTS_CRITERIA['answer']}\n"
        f"B. {WANTS_CRITERIA['items']}\nReply with A or B only."
    )


async def write_router_wants(
    examples: Sequence[RouterExample],
    writer: PhraseWriter,
    judge: PhraseWriter,
    questions: int,
    two_questions: int,
    find_and_tell: int,
    seed: int,
) -> List[RouterExample]:
    """``questions`` questions and ``find_and_tell`` find-and-tell requests,
    each about one item taken in turn from the sources of ``examples``, and
    ``two_questions`` questions about two items of any sources, written by
    ``writer`` and kept in the first item's group. A request is kept only
    when ``judge`` answers ``wants_check_prompt`` with ``A``; a reply that is
    empty, spans lines or repeats an earlier one is dropped. A writer or
    judge that fails raises naming the item."""
    by_source: dict[str, List[RouterExample]] = {}
    for example in examples:
        by_source.setdefault(example.label, []).append(example)
    sources = sorted(by_source)
    rng = random.Random(seed)
    jobs = []
    for position in range(questions):
        item = rng.choice(by_source[sources[position % len(sources)]])
        jobs.append(("question", item, question_prompt(item, position)))
    for position in range(two_questions):
        first = rng.choice(by_source[rng.choice(sources)])
        second = rng.choice(by_source[rng.choice(sources)])
        jobs.append(
            ("two_question", first, two_question_prompt(first, second, position))
        )
    for position in range(find_and_tell):
        item = rng.choice(by_source[sources[position % len(sources)]])
        jobs.append(("find_and_tell", item, find_and_tell_prompt(item, position)))

    written: List[RouterExample] = []
    seen: set[str] = set()
    dropped: Counter = Counter()
    for kind, item, prompt in jobs:
        try:
            query = (await writer(prompt)).strip().strip('"').strip()
            if not query or "\n" in query or text_key(query) in seen:
                dropped[f"{kind}:malformed_or_repeat"] += 1
                continue
            verdict = (await judge(wants_check_prompt(query))).strip()
        except Exception as exc:
            raise RuntimeError(
                f"wants request writer failed for item {item.group}"
            ) from exc
        if verdict[:1].upper() != "A":
            dropped[f"{kind}:judged_items"] += 1
            continue
        seen.add(text_key(query))
        written.append(
            RouterExample(
                query=query,
                label="answer",
                source="open",
                group=item.group,
                style=query_style(query),
                origin=f"{kind}:{item.group}",
            )
        )
    logger.info("wants requests kept %d, dropped %s", len(written), dict(dropped))
    return written


def save_written_wants(rows: Sequence[RouterExample], path: Path) -> None:
    """Record written requests so training replays them instead of an LM."""
    Path(path).write_text(
        json.dumps(
            [
                {
                    "query": r.query,
                    "label": r.label,
                    "group": r.group,
                    "origin": r.origin,
                }
                for r in rows
            ],
            indent=1,
        )
        + "\n"
    )


def load_written_wants(
    path: Optional[Path] = None, manifest: Optional[Path] = None
) -> List[RouterExample]:
    """The recorded requests at ``path`` (the shipped ones when None),
    refusing one whose group names a source ``manifest`` does not list, whose
    label is not ``answer``, or whose origin names no kind of written
    request."""
    sources = {source.name for source in read_open_router_manifest(manifest)}
    recorded = []
    for row in json.loads(Path(path or WANTS_WRITTEN).read_text()):
        source = row["group"].split(":", 1)[0]
        if source not in sources:
            raise ValueError(
                f"recorded request {row['query']!r} comes from {source}, which "
                "is not a source in the open router manifest"
            )
        if row["label"] != "answer":
            raise ValueError(
                f"recorded request {row['query']!r} has label {row['label']!r}, "
                "not 'answer'"
            )
        kind = row["origin"].split(":", 1)[0]
        if kind not in WANTS_WRITTEN_KINDS:
            raise ValueError(
                f"recorded request {row['query']!r} has origin {row['origin']!r}, "
                f"not one of the kinds {list(WANTS_WRITTEN_KINDS)}"
            )
        recorded.append(
            RouterExample(
                query=row["query"],
                label="answer",
                source="open",
                group=row["group"],
                style=query_style(row["query"]),
                origin=row["origin"],
            )
        )
    return recorded


def _labelled(example: RouterExample, label: RouterWants) -> RouterExample:
    return RouterExample(
        query=example.query,
        label=label,
        source="open",
        group=example.group,
        style=example.style,
        origin=example.origin,
    )


def wants_examples(
    written: Sequence[RouterExample],
    steps_written: Sequence[RouterExample],
    opened: Sequence[RouterExample],
    several_steps: int,
    open_questions: int,
    seed: int,
) -> List[RouterExample]:
    """The requests for an answer, then as many items to find.

    The requests for an answer are ``written``, ``several_steps`` of the
    several-steps requests of ``steps_written`` in an order shuffled from
    ``seed``, and ``open_questions`` queries of ``opened`` (the open router
    corpus) phrased as questions. The items are the two-part
    searches of ``steps_written``, then the open corpus's other queries
    until both labels have as many examples. Open queries are drawn by
    ``draw_open_queries``; a request another one repeats is taken once. Too
    few several-steps requests or open queries raises."""
    rng = random.Random(seed)
    taken = {text_key(example.query) for example in written}
    several = [e for e in steps_written if e.label == "several"]
    rng.shuffle(several)
    answers = list(written)
    for example in several:
        if len(answers) == len(written) + several_steps:
            break
        if text_key(example.query) not in taken:
            taken.add(text_key(example.query))
            answers.append(_labelled(example, "answer"))
    if len(answers) < len(written) + several_steps:
        raise ValueError(
            f"wants training needs {several_steps} several-steps requests, "
            f"the recorded steps requests hold {len(answers) - len(written)}"
        )
    items = []
    for example in steps_written:
        if example.label == "one" and text_key(example.query) not in taken:
            taken.add(text_key(example.query))
            items.append(_labelled(example, "items"))
    questions = draw_open_queries(
        [e for e in opened if e.style == "question"],
        open_questions,
        taken,
        rng,
        "answer",
    )
    if len(questions) < open_questions:
        raise ValueError(
            f"wants training needs {open_questions} open-corpus questions, "
            f"the open corpus holds {len(questions)}"
        )
    answers += questions
    needed = len(answers) - len(items)
    drawn = draw_open_queries(
        [e for e in opened if e.style != "question"], needed, taken, rng, "items"
    )
    if len(drawn) < needed:
        raise ValueError(
            f"wants training has {len(answers)} requests for an answer and "
            f"{len(items) + len(drawn)} items to find: the open corpus holds "
            "too few queries to balance them"
        )
    return [*answers, *items, *drawn]
