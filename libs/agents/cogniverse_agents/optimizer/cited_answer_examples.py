"""Worked examples for the answer writer, taken from its recorded answers.

A recorded answer is one ``cogniverse.cited_answer`` span as the quality
monitor stores it in a trigger dataset: the request, the numbered items the
writer read, what it wrote and the outcome of the citation check. An accepted
answer becomes a worked example holding the items it cites, so the writer's
prompt can carry several of them. Examples are picked evenly across the three
shapes an answer takes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dspy
from dspy.utils.exceptions import AdapterParseError

from cogniverse_agents.cited_answer_agent import (
    CitedSentence,
    UncitedAnswerError,
    checked_reply,
)
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED

# An answer's shape: every part of the request answered, part of it answered
# with the rest named in ``missing``, or no sentence and all of it missing.
ANSWERED = "answered"
PARTIAL = "partial"
UNANSWERED = "unanswered"
ANSWER_SHAPES = (ANSWERED, PARTIAL, UNANSWERED)
# How much of a request each shape answers.
_SHAPE_RANK = {UNANSWERED: 0, PARTIAL: 1, ANSWERED: 2}

EXAMPLES_PER_SHAPE = 2
# Characters one example may add to every prompt the writer sends.
EXAMPLE_MAX_CHARS = 2000
# Items an example keeps beside the ones its answer cites, and the characters
# kept of each.
EXAMPLE_UNCITED_ITEMS = 2
EXAMPLE_UNCITED_ITEM_CHARS = 200

CHECK_UNPARSED_REPLY = "the writer answered outside its schema"

_ITEM_NUMBER = re.compile(r"^\[\d+\] ")


@dataclass(frozen=True)
class RecordedAnswer:
    """One reply to a request: what was read, what was written and the
    outcome of the citation check. ``teacher`` is the teacher's reply to the
    same request from the same items, when it was asked."""

    request: str
    items: Tuple[str, ...]
    sentences: Tuple[CitedSentence, ...]
    missing: str
    check: str
    teacher: Optional["RecordedAnswer"] = None

    @property
    def accepted(self) -> bool:
        return self.check == CITED_ANSWER_CHECK_ACCEPTED

    @property
    def shape(self) -> str:
        if not self.sentences:
            return UNANSWERED
        return PARTIAL if self.missing else ANSWERED

    @property
    def short_of_teacher(self) -> bool:
        """Whether the teacher answered more of the request than this did."""
        return self.teacher is not None and answers_more(self.teacher, self)

    @property
    def uncited(self) -> Tuple[str, ...]:
        """The text of each sentence written with no citation."""
        return tuple(
            " ".join(sentence.text.split())
            for sentence in self.sentences
            if not sentence.cites and sentence.text.strip()
        )


def answers_more(reply: RecordedAnswer, other: RecordedAnswer) -> bool:
    """Whether ``reply`` passed the citation check and answers more of the
    request than ``other``: all of it where ``other`` named a part missing,
    or part of it where ``other`` answered none."""
    return reply.accepted and _SHAPE_RANK[reply.shape] > _SHAPE_RANK[other.shape]


def reply_value(reply: RecordedAnswer) -> Dict[str, Any]:
    """``reply`` as a recorded answer's output holds a teacher's reply."""
    return {
        "sentences": [sentence.model_dump() for sentence in reply.sentences],
        "missing": reply.missing,
        "check": reply.check,
    }


def _teachers_reply(request: str, items: Tuple[str, ...], value: Any) -> RecordedAnswer:
    if not isinstance(value, dict):
        raise ValueError(f"the teacher's reply to {request!r} is not an object")
    absent = [
        name
        for name, kind in (("sentences", list), ("check", str))
        if not isinstance(value.get(name), kind)
    ]
    if absent:
        raise ValueError(f"the teacher's reply to {request!r} lacks {absent}")
    return RecordedAnswer(
        request=request,
        items=items,
        sentences=tuple(CitedSentence(**sentence) for sentence in value["sentences"]),
        missing=" ".join(str(value.get("missing") or "").split()),
        check=value["check"],
    )


def recorded_answer(request: str, output: Dict[str, Any]) -> RecordedAnswer:
    """The answer a trigger dataset row holds under ``output``, with the
    teacher's reply when the row holds one.

    Raises:
        ValueError: the row does not hold a cited answer span's output.
    """
    value = output.get("value")
    if not isinstance(value, dict):
        raise ValueError(f"the row for {request!r} holds no recorded answer")
    absent = [
        name
        for name, kind in (("items", list), ("sentences", list), ("check", str))
        if not isinstance(value.get(name), kind)
    ]
    if absent or not value["items"]:
        raise ValueError(
            f"the recorded answer to {request!r} lacks {absent or ['items']}"
        )
    items = tuple(str(item) for item in value["items"])
    return RecordedAnswer(
        request=request,
        items=items,
        sentences=tuple(CitedSentence(**sentence) for sentence in value["sentences"]),
        missing=" ".join(str(value.get("missing") or "").split()),
        check=value["check"],
        teacher=(
            _teachers_reply(request, items, value["teacher"])
            if "teacher" in value
            else None
        ),
    )


def written_reply(module: Any, request: str, items: Sequence[str]) -> RecordedAnswer:
    """What ``module`` writes for ``request`` from ``items``, checked the way
    a served answer is. A reply outside the writer's schema is recorded with
    no sentence and ``CHECK_UNPARSED_REPLY``; any other failure raises."""
    try:
        prediction = module(request=request, items="\n".join(items))
    except AdapterParseError:
        return RecordedAnswer(request, tuple(items), (), "", CHECK_UNPARSED_REPLY)
    written = tuple(prediction.sentences)
    missing = " ".join(str(prediction.missing or "").split())
    try:
        checked = checked_reply(list(written), missing, len(items))
    except UncitedAnswerError as exc:
        return RecordedAnswer(request, tuple(items), written, missing, str(exc))
    return RecordedAnswer(
        request, tuple(items), tuple(checked), missing, CITED_ANSWER_CHECK_ACCEPTED
    )


def worked_example(answer: RecordedAnswer) -> dspy.Example:
    """``answer`` as an example for the writer's prompt.

    The example keeps each item the answer cites, whole, and the first
    ``EXAMPLE_UNCITED_ITEMS`` it does not cite, cut to
    ``EXAMPLE_UNCITED_ITEM_CHARS``; items are renumbered in their order and
    the citations follow. Every sentence still rests on the whole text it
    cited, and what the answer names missing is missing from fewer items.

    Raises:
        ValueError: ``answer`` did not pass the citation check.
    """
    if not answer.accepted:
        raise ValueError(
            f"only an accepted answer is an example; this one's check was "
            f"{answer.check!r}"
        )
    cited = {number for sentence in answer.sentences for number in sentence.cites}
    uncited = [
        number for number in range(1, len(answer.items) + 1) if number not in cited
    ][:EXAMPLE_UNCITED_ITEMS]
    kept = sorted(cited | set(uncited))
    renumbered = {old: new for new, old in enumerate(kept, start=1)}
    lines = []
    for old in kept:
        body = _ITEM_NUMBER.sub("", answer.items[old - 1], count=1)
        if old not in cited:
            body = body[:EXAMPLE_UNCITED_ITEM_CHARS]
        lines.append(f"[{renumbered[old]}] {body}")
    return dspy.Example(
        request=answer.request,
        items="\n".join(lines),
        sentences=[
            {
                "text": sentence.text,
                "cites": [renumbered[number] for number in sentence.cites],
            }
            for sentence in answer.sentences
        ],
        missing=answer.missing,
    ).with_inputs("request", "items")


def example_chars(example: dspy.Example) -> int:
    """Characters ``example`` adds to a prompt, less its formatting."""
    return (
        len(example["request"])
        + len(example["items"])
        + len(json.dumps(example["sentences"]))
        + len(example["missing"])
    )


class WorkedExamples:
    """The examples picked for a writer: at most ``EXAMPLES_PER_SHAPE`` of
    each answer shape, each within ``EXAMPLE_MAX_CHARS``, no request twice."""

    def __init__(self) -> None:
        self._by_shape: Dict[str, List[dspy.Example]] = {
            shape: [] for shape in ANSWER_SHAPES
        }

    def has_room(self) -> bool:
        return any(
            len(examples) < EXAMPLES_PER_SHAPE for examples in self._by_shape.values()
        )

    def offer(self, answer: RecordedAnswer) -> bool:
        """Take ``answer`` as an example when it was accepted, its shape has
        room, its request is not already an example's, and it is small
        enough. True when it was taken."""
        if not answer.accepted:
            return False
        of_shape = self._by_shape[answer.shape]
        if len(of_shape) >= EXAMPLES_PER_SHAPE:
            return False
        if any(
            example["request"] == answer.request
            for examples in self._by_shape.values()
            for example in examples
        ):
            return False
        example = worked_example(answer)
        if example_chars(example) > EXAMPLE_MAX_CHARS:
            return False
        of_shape.append(example)
        return True

    def counts(self) -> Dict[str, int]:
        return {shape: len(examples) for shape, examples in self._by_shape.items()}

    def in_order(self) -> List[dspy.Example]:
        """The examples, one of each shape in turn."""
        return [
            examples[turn]
            for turn in range(EXAMPLES_PER_SHAPE)
            for examples in self._by_shape.values()
            if turn < len(examples)
        ]


def pick_examples(accepted: Sequence[RecordedAnswer]) -> WorkedExamples:
    """Examples from ``accepted``, the smallest of each shape first."""
    picked = WorkedExamples()
    for answer in sorted(
        (answer for answer in accepted if answer.accepted),
        key=lambda answer: example_chars(worked_example(answer)),
    ):
        picked.offer(answer)
    return picked
