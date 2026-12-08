"""Worked examples for the answer writer, taken from its recorded answers.

A recorded answer is one ``cogniverse.cited_answer`` span as the quality
monitor stores it in a trigger dataset: the request, the numbered items the
writer read, what it wrote and the outcome of the citation check. An accepted
answer becomes a worked example holding the items it cites, so the writer's
prompt can carry several of them. Examples are picked evenly across the three
shapes an answer takes.

A recorded answer the teacher was asked about also holds the teacher's reply
to the same request from the same items, and the parts of the request as the
teacher judged them (``judged_parts``): which the items hold, and which each
of the two answers states.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dspy
from dspy.utils.exceptions import AdapterParseError
from pydantic import BaseModel

from cogniverse_agents.cited_answer_agent import (
    CitedSentence,
    UncitedAnswerError,
    checked_reply,
    past_budget_reason,
)
from cogniverse_foundation.config.lm_deadline import (
    LMCallDeadline,
    LMCallDeadlineExceeded,
    bound_lm_call_deadline,
)
from cogniverse_foundation.dspy import StructuredJSONAdapter
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED

# An answer's shape: every part of the request answered, part of it answered
# with the rest named in ``missing``, or no sentence and all of it missing.
ANSWERED = "answered"
PARTIAL = "partial"
UNANSWERED = "unanswered"
ANSWER_SHAPES = (ANSWERED, PARTIAL, UNANSWERED)

EXAMPLES_PER_SHAPE = 2
# Characters one example may add to every prompt the writer sends.
EXAMPLE_MAX_CHARS = 4000
# Items an example keeps beside the ones its answer cites, and the characters
# kept of each.
EXAMPLE_UNCITED_ITEMS = 2
EXAMPLE_UNCITED_ITEM_CHARS = 200

CHECK_UNPARSED_REPLY = "the writer answered outside its schema"

# How an answer with no sentence, and one naming nothing missing, are shown to
# the judge.
NO_SENTENCE = "(no sentence)"
NOTHING_TO_FIND = "(nothing)"
LEAVES_OUT = "leaves out what the items hold: "
STATES_UNHELD = "states what the items do not hold: "

_ITEM_NUMBER = re.compile(r"^\[\d+\] ")


@dataclass(frozen=True)
class JudgedPart:
    """One thing a request asks for, as the teacher judged it: whether the
    items hold it, and whether the answer and the teacher's reply each state
    it."""

    asks: str
    in_items: bool
    answer: bool
    teacher: bool


@dataclass(frozen=True)
class RecordedAnswer:
    """One reply to a request: what was read, what was written and the
    outcome of the citation check. ``teacher`` is the teacher's reply to the
    same request from the same items and ``parts`` the request's parts as the
    teacher judged them, when it was asked."""

    request: str
    items: Tuple[str, ...]
    sentences: Tuple[CitedSentence, ...]
    missing: str
    check: str
    teacher: Optional["RecordedAnswer"] = None
    parts: Tuple[JudgedPart, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.check == CITED_ANSWER_CHECK_ACCEPTED

    @property
    def shape(self) -> str:
        if not self.sentences:
            return UNANSWERED
        return PARTIAL if self.missing else ANSWERED

    @property
    def uncited(self) -> Tuple[str, ...]:
        """The text of each sentence written with no citation."""
        return tuple(
            " ".join(sentence.text.split())
            for sentence in self.sentences
            if not sentence.cites and sentence.text.strip()
        )


def left_out(parts: Sequence[JudgedPart]) -> Tuple[str, ...]:
    """What the items hold and the answer does not state."""
    return tuple(part.asks for part in parts if part.in_items and not part.answer)


def states_unheld(parts: Sequence[JudgedPart]) -> Tuple[str, ...]:
    """What the answer states though the items do not hold it."""
    return tuple(part.asks for part in parts if part.answer and not part.in_items)


def answers_what_items_hold(parts: Sequence[JudgedPart]) -> bool:
    """Whether the answer states every part the items hold and no other."""
    return all(part.answer == part.in_items for part in parts)


def teacher_answers_what_items_hold(parts: Sequence[JudgedPart]) -> bool:
    """Whether the teacher's reply states every part the items hold and no
    other."""
    return all(part.teacher == part.in_items for part in parts)


def judgment(parts: Sequence[JudgedPart]) -> str:
    """Where the answer falls short of what the items hold; empty when it
    does not."""
    return ". ".join(
        lead + "; ".join(asks)
        for lead, asks in (
            (LEAVES_OUT, left_out(parts)),
            (STATES_UNHELD, states_unheld(parts)),
        )
        if asks
    )


def parts_value(parts: Sequence[JudgedPart]) -> List[Dict[str, Any]]:
    """``parts`` as a recorded answer's output holds them."""
    return [dataclasses.asdict(part) for part in parts]


def _stored_parts(request: str, value: Any) -> Tuple[JudgedPart, ...]:
    well_formed = (
        isinstance(value, list)
        and value
        and all(
            isinstance(part, dict)
            and set(part) == {"asks", "in_items", "answer", "teacher"}
            and isinstance(part["asks"], str)
            and all(
                isinstance(part[name], bool)
                for name in ("in_items", "answer", "teacher")
            )
            for part in value
        )
    )
    if not well_formed:
        raise ValueError(f"the judged parts of {request!r} are not a list of parts")
    return tuple(JudgedPart(**part) for part in value)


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
    if ("teacher" in value) != ("parts" in value):
        raise ValueError(
            f"the recorded answer to {request!r} holds the teacher's reply or "
            "the judged parts without the other"
        )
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
        parts=_stored_parts(request, value["parts"]) if "parts" in value else (),
    )


def written_reply(
    module: Any,
    request: str,
    items: Sequence[str],
    budget_s: Optional[float] = None,
) -> RecordedAnswer:
    """What ``module`` writes for ``request`` from ``items``, checked the way
    a served answer is. A reply outside the writer's schema is recorded with
    no sentence and ``CHECK_UNPARSED_REPLY``, and one not written within
    ``budget_s`` with no sentence and the reason serving gives; any other
    failure raises."""
    deadline = None if budget_s is None else LMCallDeadline.after(budget_s)
    try:
        with bound_lm_call_deadline(deadline):
            prediction = module(request=request, items="\n".join(items))
    except AdapterParseError:
        return RecordedAnswer(request, tuple(items), (), "", CHECK_UNPARSED_REPLY)
    except LMCallDeadlineExceeded:
        if budget_s is None:
            raise
        return RecordedAnswer(
            request, tuple(items), (), "", past_budget_reason(budget_s)
        )
    written = tuple(prediction.sentences)
    missing = " ".join(str(prediction.missing or "").split())
    try:
        checked = checked_reply(list(written), missing, len(items))
    except UncitedAnswerError as exc:
        return RecordedAnswer(request, tuple(items), written, missing, str(exc))
    return RecordedAnswer(
        request, tuple(items), tuple(checked), missing, CITED_ANSWER_CHECK_ACCEPTED
    )


class PartOfRequest(BaseModel):
    """One thing the request asks for, as the judge reports it."""

    asks: str
    in_items: bool
    first: bool
    second: bool


class AnswerPartsSignature(dspy.Signature):
    """Split the request into the separate things it asks for. For each one
    say whether the items hold what it asks for and whether each answer
    states it.

    The items hold a part when what they say is enough to answer it: for a
    comparison, when they hold both sides. Text that is merely related does
    not count. An answer states a part only when one of its sentences gives
    what the part asks for; a sentence saying the information is not
    available, or a mention under "Still to find", does not."""

    request: str = dspy.InputField(desc="What the person asked for")
    items: str = dspy.InputField(desc="The items both answers were written from")
    first_answer: str = dspy.InputField()
    second_answer: str = dspy.InputField()
    parts: list[PartOfRequest] = dspy.OutputField(
        desc="Each separate thing the request asks for, in the request's order"
    )


class AnswerPartsModule(dspy.Module):
    """One LM call under ``StructuredJSONAdapter``: the judge can only answer
    with a list of parts, each carrying its three verdicts."""

    def __init__(self) -> None:
        super().__init__()
        self.dspy_adapter = StructuredJSONAdapter()
        self.judge = dspy.Predict(AnswerPartsSignature)

    def forward(
        self, request: str, items: str, first_answer: str, second_answer: str
    ) -> dspy.Prediction:
        with dspy.context(adapter=self.dspy_adapter):
            return self.judge(
                request=request,
                items=items,
                first_answer=first_answer,
                second_answer=second_answer,
            )


def answer_shown(answer: RecordedAnswer) -> str:
    """``answer`` as the judge reads it: its sentences without their
    citations, then what it names missing."""
    sentences = [sentence.text for sentence in answer.sentences] or [NO_SENTENCE]
    return "\n".join(
        [*sentences, f"Still to find: {answer.missing or NOTHING_TO_FIND}"]
    )


def answer_shown_first(request: str) -> bool:
    """Whether the answer, not the teacher's reply, is the first of the two
    the judge reads. The request decides, so neither is always first and the
    judge is not told which is which."""
    return hashlib.sha256(request.encode()).digest()[0] % 2 == 0


def judged_parts(
    module: Any, answer: RecordedAnswer, teacher: RecordedAnswer
) -> Tuple[JudgedPart, ...]:
    """The parts of ``answer``'s request as ``module`` judges them against
    the items ``answer`` was written from: which the items hold, and which
    ``answer`` and ``teacher`` each state.

    Raises:
        ValueError: the judge named no part.
        AdapterParseError: the judge answered outside its schema.
    """
    first_is_answer = answer_shown_first(answer.request)
    first, second = (answer, teacher) if first_is_answer else (teacher, answer)
    reported = module(
        request=answer.request,
        items="\n".join(answer.items),
        first_answer=answer_shown(first),
        second_answer=answer_shown(second),
    ).parts
    if not reported:
        raise ValueError(f"the judge named no part of {answer.request!r}")
    return tuple(
        JudgedPart(
            asks=" ".join(part.asks.split()),
            in_items=part.in_items,
            answer=part.first if first_is_answer else part.second,
            teacher=part.second if first_is_answer else part.first,
        )
        for part in reported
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
