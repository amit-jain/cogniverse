"""Writes the answer to a request from the items its searches found.

Every sentence of the answer cites the items it rests on by their numbers. A
sentence that cites nothing, or an item it was not given, fails the answer.
When the items answer no part of the request the answer has no sentence and
names what a further search should look for. A caller that listens
(``on_sentence``) gets each sentence once it is complete and passed its own
check, while the rest is still being written. Every reply the writer gives,
accepted or rejected, is recorded with the outcome of that check.

A request whose answer so far lacks something, and for which more items were
found, is given both (``CitedAnswerInput.answer_so_far``, ``lacking``): the
writer then writes only the sentences the new items add, each citing them,
and says whether the answer so far stands beside them (``so_far``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Annotated, Any, Callable, List, Literal, Optional

import dspy
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.search_plan_agent import FoundItem, found_lines
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.router_vocabulary import CITED_ANSWER_CAPABILITY
from cogniverse_foundation.config.lm_deadline import LMCallDeadline
from cogniverse_foundation.config.semantic_router import routed_lm_context_for_async
from cogniverse_foundation.dspy import StructuredJSONAdapter
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_ANSWER_ADDITION,
    SPAN_NAME_CITED_ANSWER,
)
from cogniverse_foundation.telemetry.span_contract import (
    CITED_ANSWER_CHECK_ACCEPTED,
    OP_ANSWER_ADDITION,
    OP_CITED_ANSWER,
    record_span_io,
)

logger = logging.getLogger(__name__)

CITED_ANSWER_AGENT = "cited_answer_agent"

# The name the trained artefact of ``AnswerAdditionModule`` is stored and
# selected under; the writer's own is held under its registered agent name.
ANSWER_ADDITION_ARTEFACT = "answer_addition"

# Characters of each passage of an item the writer reads: a document window
# of 300 encoder tokens fits whole.
ANSWER_ITEM_TEXT_CHARS = 1500

# Seconds one written answer may take.
CITED_ANSWER_BUDGET_S = 30.0


# Whether an answer so far stands beside newly found items, as the writer
# that adds to it says: ``contradicted`` when an item contradicts it.
SO_FAR_STANDS = "stands"
SO_FAR_CONTRADICTED = "contradicted"
SoFar = Literal["stands", "contradicted"]


def past_budget_reason(budget_s: float) -> str:
    """Why an answer was not written within ``budget_s``."""
    return f"no answer within {budget_s:g} s"


class CitedSentence(BaseModel):
    """One sentence of an answer and the numbers of the items it rests on.

    The schema the engine writes under asks for at least one number; a
    sentence read back from a record may still hold none."""

    text: str
    cites: List[int] = Field(json_schema_extra={"minItems": 1})


class UncitedAnswerError(ValueError):
    """An answer holds a sentence that cites nothing, or cites an item the
    writer was not given."""


class CitedAnswerSignature(dspy.Signature):
    """Answer the request from the numbered items alone.

    Write each sentence from what the items say and give the numbers of the
    items it rests on in ``cites``, never inside the sentence. Say nothing
    the items do not support. When the items answer only part of the
    request, answer that part and put a short search query for the rest in
    ``missing``. When they answer none of it, write no sentence and put a
    short search query for what is needed in ``missing``. Leave ``missing``
    empty when the sentences answer the request."""

    request: str = dspy.InputField(desc="What the person asked for")
    items: str = dspy.InputField(desc="The items found, numbered, best first")
    sentences: list[CitedSentence] = dspy.OutputField(
        desc=(
            "The answer, one sentence at a time, each with the numbers of the "
            "items it rests on; the sentence text holds no item number"
        )
    )
    missing: str = dspy.OutputField(
        desc=(
            "A short search query for the part of the request the items do "
            "not answer; an empty string when the sentences answer the request"
        )
    )


class CitedAnswerModule(dspy.Module):
    """One LM call under ``StructuredJSONAdapter``, so the engine can only
    answer with sentences that each carry at least one item number."""

    def __init__(self) -> None:
        super().__init__()
        self.dspy_adapter = StructuredJSONAdapter()
        self.writer = dspy.Predict(CitedAnswerSignature)

    def forward(self, request: str, items: str) -> dspy.Prediction:
        with dspy.context(adapter=self.dspy_adapter):
            return self.writer(request=request, items=items)


class AnswerAdditionSignature(dspy.Signature):
    """Add to an answer what newly found items say about the part it lacks.

    The answer so far was written from other items and stands as it is. Read
    the numbered items. Write a sentence only for what they say about the
    lacking part, or about another part of the request the answer so far
    does not state, and give the numbers of the items it rests on in
    ``cites``, never inside the sentence. Repeat nothing the answer so far
    states and say nothing the items do not support. When the items add
    nothing, write no sentence. Put a short search query in ``missing`` for
    the part of the request that neither the answer so far nor your sentences
    answer, and leave it empty when together they answer the request. Set
    ``so_far`` to ``contradicted``, with no sentence, only when an item
    states the opposite of a sentence of the answer so far; otherwise set it
    to ``stands``."""

    request: str = dspy.InputField(desc="What the person asked for")
    answer_so_far: str = dspy.InputField(
        desc="The sentences already written for the request, one per line"
    )
    lacking: str = dspy.InputField(desc="The part of the request they do not answer")
    items: str = dspy.InputField(desc="The items found since, numbered, best first")
    so_far: SoFar = dspy.OutputField(
        desc=(
            "contradicted when an item states the opposite of the answer so "
            "far; stands otherwise"
        )
    )
    sentences: list[CitedSentence] = dspy.OutputField(
        desc=(
            "The sentences to add, each with the numbers of the items it rests "
            "on; the sentence text holds no item number"
        )
    )
    missing: str = dspy.OutputField(
        desc=(
            "A short search query for the part of the request still "
            "unanswered; an empty string when the request is answered"
        )
    )


class AnswerAdditionModule(dspy.Module):
    """One LM call under ``StructuredJSONAdapter`` that adds to an answer:
    the engine can only write sentences that each carry at least one item
    number, and one of the two values of ``so_far``."""

    def __init__(self) -> None:
        super().__init__()
        self.dspy_adapter = StructuredJSONAdapter()
        self.adder = dspy.Predict(AnswerAdditionSignature)

    def forward(
        self, request: str, answer_so_far: str, lacking: str, items: str
    ) -> dspy.Prediction:
        with dspy.context(adapter=self.dspy_adapter):
            return self.adder(
                request=request,
                answer_so_far=answer_so_far,
                lacking=lacking,
                items=items,
            )


def checked_sentences(
    sentences: List[CitedSentence], item_count: int
) -> List[CitedSentence]:
    """``sentences`` with blank ones left out and each one's citations in
    ascending order without repeats.

    Raises:
        UncitedAnswerError: a sentence cites nothing, or cites a number
            outside ``1..item_count``.
    """
    checked: List[CitedSentence] = []
    for sentence in sentences:
        text = " ".join(sentence.text.split())
        if not text:
            continue
        cites = sorted(set(sentence.cites))
        if not cites:
            raise UncitedAnswerError(f"a sentence cites no item: '{text}'")
        outside = [number for number in cites if not 1 <= number <= item_count]
        if outside:
            raise UncitedAnswerError(
                f"a sentence cites {outside} outside the {item_count} items "
                f"given: '{text}'"
            )
        checked.append(CitedSentence(text=text, cites=cites))
    return checked


def checked_reply(
    sentences: List[CitedSentence], missing: str, item_count: int
) -> List[CitedSentence]:
    """The sentences of a reply that passes the citation check
    (``checked_sentences``).

    Raises:
        UncitedAnswerError: a sentence fails the check, or the reply has no
            sentence and ``missing`` is empty.
    """
    checked = checked_sentences(sentences, item_count)
    if not checked and not missing:
        raise UncitedAnswerError("the answer has no sentence and names nothing missing")
    return checked


def answer_text(sentences: List[CitedSentence]) -> str:
    """The answer as one paragraph, each sentence followed by its citations
    as ``[n]``."""
    return " ".join(
        f"{sentence.text} {''.join(f'[{number}]' for number in sentence.cites)}"
        for sentence in sentences
    )


class SentenceReader:
    """Hands over the sentences of an answer while it is being written.

    ``read`` takes the LM's JSON response as far as it is written and calls
    ``on_sentence`` for each entry of its ``sentences`` that is complete and
    passes the citation check, in order and once. The first one that fails
    the check ends the reading; the check of the whole reply then fails the
    answer.
    """

    _LIST_OPENS = re.compile(r'"sentences"\s*:\s*\[')
    _SO_FAR = re.compile(r'"so_far"\s*:\s*"([a-z_]*)"')

    def __init__(
        self,
        item_count: int,
        on_sentence: Callable[[CitedSentence], None],
        adds: bool = False,
    ) -> None:
        """``adds``: the reply adds to an answer so far, and a sentence is
        handed over only once the reply has said that answer stands."""
        self._item_count = item_count
        self._on_sentence = on_sentence
        self._decoder = json.JSONDecoder()
        self._at: Optional[int] = None
        self._handed = 0
        self._failed = False
        self._held = adds

    def read(self, response: str) -> None:
        if self._held:
            said = self._SO_FAR.search(response)
            if said is None or said.group(1) != SO_FAR_STANDS:
                return
            self._held = False
        if self._at is None:
            opens = self._LIST_OPENS.search(response)
            if opens is None:
                return
            self._at = opens.end()
        while not self._failed:
            start = self._at
            while start < len(response) and response[start] in ", \t\r\n":
                start += 1
            try:
                value, self._at = self._decoder.raw_decode(response, start)
            except ValueError:
                return
            try:
                checked = checked_sentences(
                    [CitedSentence.model_validate(value)], self._item_count
                )
            except ValueError:
                self._failed = True
                return
            self._hand_over(checked)

    def finish(self, sentences: List[CitedSentence]) -> None:
        """Hand over those of the accepted reply's ``sentences`` that ``read``
        has not."""
        self._hand_over(sentences[self._handed :])

    def _hand_over(self, sentences: List[CitedSentence]) -> None:
        for sentence in sentences:
            self._handed += 1
            self._on_sentence(sentence)


class CitedAnswerInput(AgentInput):
    query: str = Field(..., description="The request as the person typed it")
    tenant_id: str = Field(..., description="Tenant identifier (per-request)")
    items: List[FoundItem] = Field(
        ..., description="The items found, best first; citation n is item n"
    )
    budget_s: Optional[float] = Field(
        None, description="Seconds the answer may take; None: no bound"
    )
    answer_so_far: List[str] = Field(
        default_factory=list,
        description=(
            "The sentences already written for the request from other items; "
            "given, the writer writes only what ``items`` add to them"
        ),
    )
    lacking: str = Field(
        "", description="The part of the request the answer so far does not answer"
    )
    on_sentence: Annotated[
        Optional[Callable[[CitedSentence], None]], SkipJsonSchema()
    ] = Field(
        None,
        exclude=True,
        description=(
            "Called with each sentence once it is complete and passed the "
            "citation check, while the rest is being written"
        ),
    )


class CitedAnswerOutput(AgentOutput):
    sentences: List[CitedSentence] = Field(
        ...,
        description=(
            "The answer's sentences, each with the items it cites; none when "
            "the items answer no part of the request"
        ),
    )
    text: str = Field(..., description="The answer as one paragraph with [n] marks")
    missing: str = Field("", description="The part of the request left unanswered")
    so_far: SoFar = Field(
        SO_FAR_STANDS,
        description=(
            "For a request given an answer so far: contradicted when an item "
            "contradicts it, in which case there is no sentence"
        ),
    )


class CitedAnswerDeps(AgentDeps):
    """Dependencies for CitedAnswerAgent."""


class AnswerReply(BaseModel):
    """An answer as a writer answers it: its sentences, each with the items
    it cites, the part of the request left unanswered and, for a request
    given an answer so far, whether that answer stands beside the items."""

    sentences: List[CitedSentence]
    missing: str = ""
    so_far: SoFar = SO_FAR_STANDS


def checked_answer(
    telemetry_manager: Any, input: CitedAnswerInput, reply: AnswerReply
) -> CitedAnswerOutput:
    """The answer to ``input``'s request out of what its writer answered,
    once it passes the citation check (``checked_reply``). Either outcome is
    recorded (``record_answer``).

    A reply to a request given an answer so far that says the items
    contradict it is an answer with no sentence: what it wrote beside that
    is recorded and is no part of any answer.

    Raises:
        UncitedAnswerError: the reply fails the check.
    """
    lines = found_lines(input.items, ANSWER_ITEM_TEXT_CHARS)
    written = list(reply.sentences)
    missing = " ".join(reply.missing.split())
    so_far = reply.so_far if input.answer_so_far else SO_FAR_STANDS
    as_written = {
        "sentences": [sentence.model_dump() for sentence in written],
        "text": answer_text(written),
        "missing": missing,
        "so_far": so_far,
    }
    if so_far == SO_FAR_CONTRADICTED:
        record_answer(
            telemetry_manager,
            input,
            lines,
            {**as_written, "check": CITED_ANSWER_CHECK_ACCEPTED},
        )
        return CitedAnswerOutput(sentences=[], text="", missing=missing, so_far=so_far)
    try:
        sentences = checked_reply(written, missing, len(input.items))
    except UncitedAnswerError as exc:
        record_answer(
            telemetry_manager, input, lines, {**as_written, "check": str(exc)}
        )
        raise
    output = CitedAnswerOutput(
        sentences=sentences, text=answer_text(sentences), missing=missing
    )
    record_answer(
        telemetry_manager,
        input,
        lines,
        {**output.model_dump(), "check": CITED_ANSWER_CHECK_ACCEPTED},
    )
    return output


def record_answer(
    telemetry_manager: Any, input: CitedAnswerInput, lines: List[str], reply: dict
) -> None:
    """One span carrying what the writer read, what it wrote and the outcome
    of the citation check: ``cogniverse.cited_answer`` for a whole answer,
    ``cogniverse.answer_addition`` for sentences added to an answer so far,
    which also carries that answer and what the writer was told it lacks."""
    output = {"items": lines, **reply}
    if input.answer_so_far:
        _record(
            telemetry_manager,
            input.tenant_id,
            input.query,
            name=SPAN_NAME_ANSWER_ADDITION,
            operation=OP_ANSWER_ADDITION,
            output={
                "answer_so_far": list(input.answer_so_far),
                "lacking": input.lacking or input.query,
                **output,
            },
        )
        return
    output.pop("so_far", None)
    _record(
        telemetry_manager,
        input.tenant_id,
        input.query,
        name=SPAN_NAME_CITED_ANSWER,
        operation=OP_CITED_ANSWER,
        output=output,
    )


def record_answer_added_to(
    telemetry_manager: Any,
    tenant_id: str,
    request: str,
    items: List[FoundItem],
    sentences: List[CitedSentence],
    missing: str,
    kept: int,
) -> None:
    """One ``cogniverse.cited_answer`` span for the answer ``request`` holds
    once sentences were added to it: every item it may cite, its first
    ``kept`` sentences as first written and the added ones after them, each
    citing ``items`` by number, and what is still missing. Every sentence
    passed the citation check where it was written."""
    _record(
        telemetry_manager,
        tenant_id,
        request,
        name=SPAN_NAME_CITED_ANSWER,
        operation=OP_CITED_ANSWER,
        output={
            "items": found_lines(items, ANSWER_ITEM_TEXT_CHARS),
            "sentences": [sentence.model_dump() for sentence in sentences],
            "text": answer_text(sentences),
            "missing": missing,
            "check": CITED_ANSWER_CHECK_ACCEPTED,
            "kept": kept,
        },
    )


def _record(
    telemetry_manager: Any,
    tenant_id: str,
    request: str,
    *,
    name: str,
    operation: str,
    output: dict,
) -> None:
    if telemetry_manager is None:
        return
    try:
        with telemetry_manager.span(name=name, tenant_id=tenant_id) as span:
            record_span_io(
                span, input_value=request, output=output, operation=operation
            )
    except Exception as exc:
        logger.warning(
            "Failed to emit cited answer telemetry: tenant=%s error=%s",
            tenant_id,
            exc,
        )


class CitedAnswerAgent(
    MemoryAwareMixin, A2AAgent[CitedAnswerInput, CitedAnswerOutput, CitedAnswerDeps]
):
    """Writes a request's answer from the items found, each sentence cited,
    or the sentences more items add to an answer already written."""

    # Every input of a call is on its span, so a recorded call asks the
    # served prompt again; a strategy read at call time would not be on it.
    reads_strategies = False

    def __init__(self, deps: CitedAnswerDeps) -> None:
        self.answer_module = CitedAnswerModule()
        self.addition_module = AnswerAdditionModule()
        super().__init__(
            deps=deps,
            config=A2AAgentConfig(
                agent_name=CITED_ANSWER_AGENT,
                agent_description=(
                    "Writes an answer from found items, each sentence cited"
                ),
                capabilities=[CITED_ANSWER_CAPABILITY],
            ),
            dspy_module=self.answer_module,
        )

    async def _process_impl(self, input: CitedAnswerInput) -> CitedAnswerOutput:
        if not input.items:
            raise ValueError("an answer needs at least one found item")
        routed_lm = await routed_lm_context_for_async(
            self._config_manager, input.tenant_id, CITED_ANSWER_AGENT
        )
        deadline = (
            None if input.budget_s is None else LMCallDeadline.after(input.budget_s)
        )
        lines = found_lines(input.items, ANSWER_ITEM_TEXT_CHARS)
        adds = bool(input.answer_so_far)
        reader = (
            None
            if input.on_sentence is None
            else SentenceReader(len(input.items), input.on_sentence, adds=adds)
        )
        asked = (
            {
                "answer_so_far": "\n".join(input.answer_so_far),
                "lacking": input.lacking or input.query,
            }
            if adds
            else {}
        )
        with routed_lm:
            prediction = await asyncio.wait_for(
                self.call_dspy(
                    self.addition_module if adds else self.answer_module,
                    output_field="sentences",
                    on_output=None if reader is None else reader.read,
                    deadline=deadline,
                    request=input.query,
                    items="\n".join(lines),
                    **asked,
                ),
                timeout=input.budget_s,
            )
        output = checked_answer(
            self.telemetry_manager,
            input,
            AnswerReply(
                sentences=list(prediction.sentences),
                missing=str(prediction.missing or ""),
                so_far=prediction.so_far if adds else SO_FAR_STANDS,
            ),
        )
        if reader is not None:
            reader.finish(output.sentences)
        return output
