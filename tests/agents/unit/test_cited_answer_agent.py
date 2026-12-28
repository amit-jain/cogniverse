"""An answer written from found items: what the writer reads, how its
sentences and citations are checked, and what happens when it does not
answer or cites what it was not given."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import dspy
import pytest
from dspy.utils.exceptions import AdapterParseError, LMTransportError

from cogniverse_agents.cited_answer_agent import (
    ANSWER_ADDITION_ARTEFACT,
    ANSWER_ITEM_TEXT_CHARS,
    AnswerAdditionModule,
    CitedAnswerAgent,
    CitedAnswerDeps,
    CitedAnswerInput,
    CitedAnswerModule,
    CitedAnswerOutput,
    CitedSentence,
    SentenceReader,
    UncitedAnswerError,
    answer_text,
    checked_sentences,
    record_answer_added_to,
)
from cogniverse_agents.search_plan_agent import FoundItem
from cogniverse_core.agents.base import (
    COMPILED_MODULE_PROMPT_KEY,
    serialize_compiled_module,
)
from cogniverse_foundation.config.routed_lm import RoutedLM
from cogniverse_foundation.config.semantic_router import create_routed_lm
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SemanticRouterConfig,
)
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_ANSWER_ADDITION,
    SPAN_NAME_CITED_ANSWER,
)
from cogniverse_foundation.telemetry.span_contract import (
    CITED_ANSWER_CHECK_ACCEPTED,
    OP_ANSWER_ADDITION,
    OP_CITED_ANSWER,
)
from tests.agents.unit._recording_telemetry import (
    FailingTelemetryManager,
    RecordingTelemetryManager,
)
from tests.utils.recorded_endpoints import RECORDED_REFUSAL, recorded_completion_lm

QUERY = "compare the snow clips and write up how they differ"
ITEMS = [
    FoundItem(
        source="video",
        title="Snow  day\nshovelling",
        text="A man  shovels\nsnow off a driveway   while a plough passes.",
    ),
    FoundItem(source="video", title="Night blizzard", text="y" * 1501),
    FoundItem(source="wiki", title="", text=""),
]
ITEMS_TEXT = (
    "[1] video: Snow day shovelling - A man shovels snow off a driveway "
    "while a plough passes.\n"
    "[2] video: Night blizzard - " + "y" * ANSWER_ITEM_TEXT_CHARS + "\n"
    "[3] wiki: (untitled)"
)


def _sentence(text: str, *cites: int) -> CitedSentence:
    return CitedSentence(text=text, cites=list(cites))


def _answer(*sentences: tuple, missing: str = "") -> str:
    return json.dumps(
        {
            "sentences": [
                {"text": text, "cites": list(cites)} for text, cites in sentences
            ],
            "missing": missing,
        }
    )


def _input(**overrides) -> CitedAnswerInput:
    return CitedAnswerInput(
        **{
            "query": QUERY,
            "tenant_id": "acme:prod",
            "items": ITEMS,
            "budget_s": 10.0,
            **overrides,
        }
    )


def _agent(telemetry=None) -> CitedAnswerAgent:
    agent = CitedAnswerAgent(deps=CitedAnswerDeps())
    agent.telemetry_manager = telemetry
    return agent


class _AnswerSpanFails(RecordingTelemetryManager):
    def span(self, name, tenant_id, start_time=None):
        if name == SPAN_NAME_CITED_ANSWER:
            return FailingTelemetryManager().span(name, tenant_id)
        return super().span(name, tenant_id, start_time)


class TestCheckedSentences:
    def test_citations_are_sorted_without_repeats_and_blank_sentences_dropped(self):
        assert checked_sentences(
            [
                _sentence("  One clip  is\nshot by day. ", 2, 1, 2),
                _sentence("   "),
                _sentence("The other is at night.", 3),
            ],
            3,
        ) == [
            _sentence("One clip is shot by day.", 1, 2),
            _sentence("The other is at night.", 3),
        ]

    def test_a_sentence_that_cites_nothing_fails_the_answer(self):
        with pytest.raises(UncitedAnswerError) as raised:
            checked_sentences(
                [_sentence("Day clip.", 1), _sentence("Snow is cold.")], 3
            )

        assert str(raised.value) == "a sentence cites no item: 'Snow is cold.'"

    @pytest.mark.parametrize("cites, outside", [((1, 4), [4]), ((0,), [0])])
    def test_a_citation_outside_the_items_given_fails_the_answer(self, cites, outside):
        with pytest.raises(UncitedAnswerError) as raised:
            checked_sentences([_sentence("Day clip.", *cites)], 3)

        assert str(raised.value) == (
            f"a sentence cites {outside} outside the 3 items given: 'Day clip.'"
        )

    @pytest.mark.parametrize("sentences", [[], [CitedSentence(text=" ", cites=[1])]])
    def test_an_answer_without_words_has_no_sentence(self, sentences):
        assert checked_sentences(sentences, 3) == []


def test_the_answer_text_marks_each_sentence_with_its_citations():
    assert (
        answer_text([_sentence("One is by day.", 1, 3), _sentence("One at night.", 2)])
        == "One is by day. [1][3] One at night. [2]"
    )


class TestTheWriterReadsAndAnswers:
    async def test_the_writer_reads_the_request_and_the_numbered_items(self):
        requests: list = []
        answer = _answer(
            ("A man shovels a  driveway by day.", (1,)),
            ("The other clip is a blizzard at night.", (2, 2)),
            missing=" who filmed\nthem ",
        )
        telemetry = RecordingTelemetryManager()
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent(telemetry).process(_input())

        sentences = [
            _sentence("A man shovels a driveway by day.", 1),
            _sentence("The other clip is a blizzard at night.", 2),
        ]
        assert out == CitedAnswerOutput(
            sentences=sentences,
            text=(
                "A man shovels a driveway by day. [1] "
                "The other clip is a blizzard at night. [2]"
            ),
            missing="who filmed them",
        )
        [request] = requests
        system, user = request["messages"]
        assert (system["role"], user["role"]) == ("system", "user")
        assert user["content"] == (
            f"[[ ## request ## ]]\n{QUERY}\n\n"
            f"[[ ## items ## ]]\n{ITEMS_TEXT}\n\n"
            "Respond with a JSON object in the following order of fields: "
            "`sentences` (must be formatted as a valid Python "
            "list[CitedSentence]), then `missing`."
        )
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["sentences", "missing"]
        assert schema["$defs"]["CitedSentence"]["required"] == ["text", "cites"]
        assert schema["$defs"]["CitedSentence"]["properties"]["cites"] == {
            "items": {"type": "integer"},
            "minItems": 1,
            "title": "Cites",
            "type": "array",
        }
        assert [call["name"] for call in telemetry.calls] == [
            "CitedAnswerAgent.process",
            SPAN_NAME_CITED_ANSWER,
        ]
        recorded = telemetry.spans[1].attributes
        assert (recorded["input.value"], recorded["operation"]) == (
            QUERY,
            OP_CITED_ANSWER,
        )
        assert json.loads(recorded["output.value"]) == {
            "items": ITEMS_TEXT.split("\n"),
            "sentences": [sentence.model_dump() for sentence in sentences],
            "text": out.text,
            "missing": "who filmed them",
            "check": CITED_ANSWER_CHECK_ACCEPTED,
        }

    async def test_items_that_answer_nothing_give_no_sentence_and_what_is_missing(
        self,
    ):
        answer = _answer(missing=" snow clips  filmed at night ")
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            out = await _agent().process(_input())

        assert out == CitedAnswerOutput(
            sentences=[], text="", missing="snow clips filmed at night"
        )

    async def test_no_items_raise_before_the_writer_is_called(self):
        requests: list = []
        with recorded_completion_lm(_answer(("x", (1,))), requests) as lm:
            with dspy.context(lm=lm):
                with pytest.raises(ValueError) as raised:
                    await _agent().process(_input(items=[]))

        assert str(raised.value) == "an answer needs at least one found item"
        assert requests == []

    @pytest.mark.expects_telemetry_loss_warning
    async def test_an_answer_span_that_cannot_be_recorded_leaves_the_answer(
        self, caplog
    ):
        with recorded_completion_lm(_answer(("Day clip.", (1,)))) as lm:
            with dspy.context(lm=lm):
                out = await _agent(_AnswerSpanFails()).process(_input())

        assert out == CitedAnswerOutput(
            sentences=[_sentence("Day clip.", 1)], text="Day clip. [1]", missing=""
        )
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_agents.cited_answer_agent"
        ] == [
            "Failed to emit cited answer telemetry: tenant=acme:prod "
            "error=collector unreachable"
        ]


def _recorded_reply(telemetry: RecordingTelemetryManager) -> dict:
    """The one writer reply ``telemetry`` recorded, with its span input."""
    [index] = [
        i
        for i, call in enumerate(telemetry.calls)
        if call["name"] == SPAN_NAME_CITED_ANSWER
    ]
    attributes = telemetry.spans[index].attributes
    return {
        "tenant_id": telemetry.calls[index]["tenant_id"],
        "input": attributes["input.value"],
        "operation": attributes["operation"],
        "output": json.loads(attributes["output.value"]),
    }


class TestARejectedReplyIsRecorded:
    @pytest.mark.parametrize(
        "written, missing, check",
        [
            (
                [
                    ("Day clip.", (1,)),
                    ("Who  filmed them is not in the provided items.", ()),
                ],
                "",
                "a sentence cites no item: 'Who filmed them is not in the "
                "provided items.'",
            ),
            (
                [("Day clip.", (1,)), ("A third clip shows rain.", (4, 1))],
                " who filmed\nthem ",
                "a sentence cites [4] outside the 3 items given: 'A third clip "
                "shows rain.'",
            ),
            ([(" ", (1,))], "", "the answer has no sentence and names nothing missing"),
        ],
    )
    async def test_the_span_holds_what_was_written_and_why_it_was_rejected(
        self, written, missing, check
    ):
        telemetry = RecordingTelemetryManager()
        answer = _answer(*written, missing=missing)
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent(telemetry).process(_input())

        assert str(raised.value) == check
        sentences = [_sentence(text, *cites) for text, cites in written]
        assert _recorded_reply(telemetry) == {
            "tenant_id": "acme:prod",
            "input": QUERY,
            "operation": OP_CITED_ANSWER,
            "output": {
                "items": ITEMS_TEXT.split("\n"),
                "sentences": [sentence.model_dump() for sentence in sentences],
                "text": answer_text(sentences),
                "missing": " ".join(missing.split()),
                "check": check,
            },
        }

    @pytest.mark.expects_telemetry_loss_warning
    async def test_a_span_that_cannot_be_recorded_leaves_the_rejection(self, caplog):
        answer = _answer(("Snow is cold.", ()))
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent(_AnswerSpanFails()).process(_input())

        assert str(raised.value) == "a sentence cites no item: 'Snow is cold.'"
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_agents.cited_answer_agent"
        ] == [
            "Failed to emit cited answer telemetry: tenant=acme:prod "
            "error=collector unreachable"
        ]

    async def test_a_reply_outside_the_schema_records_no_answer(self):
        telemetry = RecordingTelemetryManager()
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError):
                await _agent(telemetry).process(_input())

        assert [call["name"] for call in telemetry.calls] == [
            "CitedAnswerAgent.process"
        ]


class TestTheWriterDoesNotAnswer:
    async def test_an_answer_outside_the_schema_raises(self):
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError) as raised:
                await _agent().process(_input())

        assert raised.value.lm_response == RECORDED_REFUSAL

    async def test_a_sentence_citing_an_item_it_was_not_given_raises(self):
        answer = _answer(("Day clip.", (1,)), ("A third clip shows rain.", (4,)))
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent().process(_input())

        assert str(raised.value) == (
            "a sentence cites [4] outside the 3 items given: 'A third clip shows rain.'"
        )

    async def test_no_sentence_and_nothing_missing_raises(self):
        with recorded_completion_lm(_answer((" ", (1,)))) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent().process(_input())

        assert str(raised.value) == (
            "the answer has no sentence and names nothing missing"
        )

    async def test_an_lm_that_is_down_raises(self):
        lm = dspy.LM(
            model="openai/dead",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
            timeout=3,
        )
        with dspy.context(lm=lm):
            with pytest.raises(LMTransportError) as raised:
                await _agent().process(_input())

        assert str(raised.value) == (
            "[openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )

    async def test_an_answer_past_the_budget_raises_at_the_budget(self):
        hold_s = 3.0

        def slow(_request):
            time.sleep(hold_s)
            return _answer(("Day clip.", (1,)))

        with recorded_completion_lm(slow) as lm, dspy.context(lm=lm):
            started = time.perf_counter()
            with pytest.raises(asyncio.TimeoutError):
                await _agent().process(_input(budget_s=0.5))
            elapsed = time.perf_counter() - started

        assert 0.5 <= elapsed < hold_s


async def test_concurrent_answers_each_cite_their_own_items():
    """Eight requests on one agent, all at the LM together: each answer is
    written for the request whose items it was sent."""
    count = 8
    barrier = asyncio.Barrier(count)
    loop = asyncio.get_running_loop()

    def answer(request):
        asyncio.run_coroutine_threadsafe(barrier.wait(), loop).result(timeout=20)
        user = request["messages"][1]["content"]
        number = user.split("[1] video: clip ")[1].split(" ")[0]
        assert f"[[ ## request ## ]]\nrequest {number}\n" in user
        return _answer((f"Clip {number} shows snow.", (1,)))

    agent = _agent()
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        outs = await asyncio.gather(
            *(
                agent.process(
                    _input(
                        query=f"request {n}",
                        items=[FoundItem(source="video", title=f"clip {n} x")],
                    )
                )
                for n in range(count)
            )
        )

    assert outs == [
        CitedAnswerOutput(
            sentences=[_sentence(f"Clip {n} shows snow.", 1)],
            text=f"Clip {n} shows snow. [1]",
            missing="",
        )
        for n in range(count)
    ]


DAY = _sentence("Day clip.", 1)
NIGHT = _sentence("Night clip, a blizzard.", 2)


class TestSentencesAreHandedOverWhileTheRestIsWritten:
    async def test_each_sentence_arrives_before_the_writer_goes_on(self):
        """The writer goes on only when the sentence before it was handed
        over; it says what had arrived each time it did."""
        handed: list = []
        arrived = [threading.Event(), threading.Event()]
        seen_by_writer: list = []

        def answer(_request):
            yield '{"sentences": [{"text": "Day clip.", "cites": [1]}'
            assert arrived[0].wait(10)
            seen_by_writer.append(list(handed))
            yield ', {"text": "Night clip, a bliz'
            yield 'zard.", "cites": [2, 2]}'
            assert arrived[1].wait(10)
            seen_by_writer.append(list(handed))
            yield '], "missing": "who filmed them"}'

        def on_sentence(sentence):
            handed.append(sentence)
            arrived[len(handed) - 1].set()

        requests: list = []
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent().process(_input(on_sentence=on_sentence))

        assert seen_by_writer == [[DAY], [DAY, NIGHT]]
        assert handed == [DAY, NIGHT]
        assert out == CitedAnswerOutput(
            sentences=[DAY, NIGHT],
            text="Day clip. [1] Night clip, a blizzard. [2]",
            missing="who filmed them",
        )
        assert [request.get("stream") for request in requests] == [True]

    async def test_the_reply_is_the_one_an_unwatched_writer_gives(self):
        requests: list = []
        answer = _answer(
            ('She said "snow [1], {2}" —\nthen left.', (3, 1)),
            ("  ", (1,)),
            ("Night \\ clip.", (2,)),
            missing="who",
        )
        handed: list = []
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            unwatched = await _agent().process(_input())
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            watched = await _agent().process(_input(on_sentence=handed.append))

        assert watched == unwatched
        assert handed == [
            _sentence('She said "snow [1], {2}" — then left.', 1, 3),
            _sentence("Night \\ clip.", 2),
        ]
        assert handed == unwatched.sentences
        streamed = [request.pop("stream", None) for request in requests]
        assert streamed == [None, True]
        assert requests[0]["messages"] == requests[1]["messages"]
        assert requests[0]["response_format"] == requests[1]["response_format"]

    async def test_a_reply_that_arrives_whole_still_hands_over_every_sentence(self):
        handed: list = []
        whole = _answer(("Day clip.", (1,)), ("Night clip, a blizzard.", (2,)))
        with recorded_completion_lm(lambda _: [whole]) as lm, dspy.context(lm=lm):
            await _agent().process(_input(on_sentence=handed.append))

        assert handed == [DAY, NIGHT]

    @pytest.mark.parametrize(
        "second, check",
        [
            (
                ("Snow is cold.", ()),
                "a sentence cites no item: 'Snow is cold.'",
            ),
            (
                ("Rain falls.", (4,)),
                "a sentence cites [4] outside the 3 items given: 'Rain falls.'",
            ),
        ],
    )
    async def test_a_sentence_that_fails_the_check_and_those_after_it_are_kept_back(
        self, second, check
    ):
        handed: list = []
        answer = _answer(("Day clip.", (1,)), second, ("Night clip, a blizzard.", (2,)))
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent().process(_input(on_sentence=handed.append))

        assert str(raised.value) == check
        assert handed == [DAY]

    async def test_a_reply_outside_the_schema_hands_over_nothing(self):
        handed: list = []
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError) as raised:
                await _agent().process(_input(on_sentence=handed.append))

        assert raised.value.lm_response == RECORDED_REFUSAL
        assert handed == []

    async def test_an_lm_that_is_down_raises_what_an_unwatched_writer_does(self):
        lm = dspy.LM(
            model="openai/dead",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
            timeout=3,
        )
        handed: list = []
        with dspy.context(lm=lm):
            with pytest.raises(LMTransportError) as raised:
                await _agent().process(_input(on_sentence=handed.append))

        assert str(raised.value) == (
            "[openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )
        assert handed == []

    async def test_an_answer_through_the_semantic_router_is_handed_over(self):
        """The LM the runtime binds for the writer: a tenant's routed LM."""
        requests: list = []
        handed: list = []
        whole = _answer(("Day clip.", (1,)), ("Night clip, a blizzard.", (2,)))
        with recorded_completion_lm(whole, requests) as endpoint:
            lm = create_routed_lm(
                LLMEndpointConfig(
                    model="openai/writer", api_base="http://127.0.0.1:9/v1"
                ),
                SemanticRouterConfig(
                    enabled=True, semantic_router_url=endpoint.kwargs["api_base"]
                ),
                "acme:prod",
                "default",
                call_site="cited_answer_agent",
            )
            with dspy.context(lm=lm):
                out = await _agent().process(_input(on_sentence=handed.append))
                again = await _agent().process(_input(on_sentence=handed.append))

        assert type(lm) is RoutedLM
        assert handed == [DAY, NIGHT, DAY, NIGHT]
        assert out.sentences == again.sentences == [DAY, NIGHT]
        assert [request["stream"] for request in requests] == [True]

    @pytest.mark.parametrize("stopped_by", ["budget", "caller"])
    async def test_a_stopped_writer_call_hangs_up_on_the_lm(self, stopped_by):
        """Once nobody waits for the answer the LM's connection is closed, so
        the engine stops writing it."""
        first = asyncio.Event()
        loop = asyncio.get_running_loop()
        stopped = threading.Event()

        def answer(_request):
            yield '{"sentences": [{"text": "Day clip.", "cites": [1]}'
            assert stopped.wait(10)
            for _ in range(200):
                time.sleep(0.02)
                yield ", "

        handed: list = []

        def on_sentence(sentence):
            handed.append(sentence)
            loop.call_soon(first.set)

        hung_up: list = []
        budget_s = 1.0 if stopped_by == "budget" else 10.0
        with recorded_completion_lm(answer, hung_up=hung_up) as lm:
            with dspy.context(lm=lm):
                writing = asyncio.create_task(
                    _agent().process(_input(budget_s=budget_s, on_sentence=on_sentence))
                )
                await asyncio.wait_for(first.wait(), 10)
                if stopped_by == "caller":
                    writing.cancel()
                [outcome] = await asyncio.gather(writing, return_exceptions=True)
                stopped.set()
                async with asyncio.timeout(10):
                    while not hung_up:
                        await asyncio.sleep(0.01)

        assert type(outcome) is (
            asyncio.CancelledError if stopped_by == "caller" else TimeoutError
        )
        assert handed == [DAY]
        assert [request["stream"] for request in hung_up] == [True]

    async def test_concurrent_answers_hand_over_only_their_own_sentences(self):
        """Eight requests on one agent, every writer half way through its
        answer before any goes on."""
        count = 8
        half_way = threading.Barrier(count)

        def answer(request):
            user = request["messages"][1]["content"]
            number = user.split("[1] video: clip ")[1].split(" ")[0]
            first = {"text": f"Clip {number} by day.", "cites": [1]}
            second = {"text": f"Clip {number} by night.", "cites": [2]}
            yield '{"sentences": [' + json.dumps(first)
            half_way.wait(timeout=20)
            yield ", " + json.dumps(second)
            yield '], "missing": ""}'

        agent = _agent()
        handed: dict = {n: [] for n in range(count)}
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            await asyncio.gather(
                *(
                    agent.process(
                        _input(
                            query=f"request {n}",
                            items=[
                                FoundItem(source="video", title=f"clip {n} x"),
                                FoundItem(source="video", title=f"clip {n} y"),
                            ],
                            budget_s=30.0,
                            on_sentence=handed[n].append,
                        )
                    )
                    for n in range(count)
                )
            )

        assert handed == {
            n: [
                _sentence(f"Clip {n} by day.", 1),
                _sentence(f"Clip {n} by night.", 2),
            ]
            for n in range(count)
        }

    def test_the_listener_is_no_part_of_the_input_s_schema_or_record(self):
        assert sorted(CitedAnswerInput.model_json_schema()["properties"]) == [
            "answer_so_far",
            "budget_s",
            "items",
            "lacking",
            "query",
            "tenant_id",
        ]
        assert sorted(_input(on_sentence=print).model_dump()) == [
            "answer_so_far",
            "budget_s",
            "items",
            "lacking",
            "query",
            "tenant_id",
        ]


SO_FAR = ["A man shovels a driveway by day.", "The other clip is a blizzard."]
LACKING = "who filmed the clips"
FOUND_SINCE = [
    FoundItem(
        source="document",
        title="Credits",
        text="Both snow clips were  filmed by Ana Ruiz.",
    ),
    FoundItem(source="wiki", title="Reel notes", text="The reel opens at night."),
]
FOUND_SINCE_TEXT = (
    "[1] document: Credits - Both snow clips were filmed by Ana Ruiz.\n"
    "[2] wiki: Reel notes - The reel opens at night."
)
FILMED = _sentence("Ana Ruiz filmed both clips.", 1)
FILMED_JSON = '"sentences": [{"text": "Ana Ruiz filmed both clips.", "cites": [1]}]'


def _addition(*sentences: tuple, missing: str = "", so_far: str = "stands") -> str:
    return json.dumps(
        {
            "so_far": so_far,
            "sentences": [
                {"text": text, "cites": list(cites)} for text, cites in sentences
            ],
            "missing": missing,
        }
    )


def _adding(**overrides) -> CitedAnswerInput:
    return _input(
        **{
            "items": FOUND_SINCE,
            "answer_so_far": SO_FAR,
            "lacking": LACKING,
            **overrides,
        }
    )


def _recorded_addition(telemetry: RecordingTelemetryManager) -> dict:
    """The one addition ``telemetry`` recorded, with its span input."""
    [index] = [
        i
        for i, call in enumerate(telemetry.calls)
        if call["name"] == SPAN_NAME_ANSWER_ADDITION
    ]
    attributes = telemetry.spans[index].attributes
    return {
        "input": attributes["input.value"],
        "operation": attributes["operation"],
        "output": json.loads(attributes["output.value"]),
    }


class TestSentencesAreAddedToAnAnswer:
    async def test_the_writer_reads_the_answer_so_far_what_it_lacks_and_the_new_items(
        self,
    ):
        requests: list = []
        telemetry = RecordingTelemetryManager()
        answer = _addition(
            ("Ana Ruiz  filmed both clips.", (1, 1)), missing=" when  they were shot "
        )
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent(telemetry).process(_adding())

        assert out == CitedAnswerOutput(
            sentences=[FILMED],
            text="Ana Ruiz filmed both clips. [1]",
            missing="when they were shot",
            so_far="stands",
        )
        [request] = requests
        assert request["messages"][1]["content"] == (
            f"[[ ## request ## ]]\n{QUERY}\n\n"
            f"[[ ## answer_so_far ## ]]\n{SO_FAR[0]}\n{SO_FAR[1]}\n\n"
            f"[[ ## lacking ## ]]\n{LACKING}\n\n"
            f"[[ ## items ## ]]\n{FOUND_SINCE_TEXT}\n\n"
            "Respond with a JSON object in the following order of fields: "
            "`so_far` (must be formatted as a valid Python Literal['stands', "
            "'contradicted']), then `sentences` (must be formatted as a valid "
            "Python list[CitedSentence]), then `missing`."
        )
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["so_far", "sentences", "missing"]
        assert schema["properties"]["so_far"]["enum"] == ["stands", "contradicted"]
        assert schema["$defs"]["CitedSentence"]["properties"]["cites"]["minItems"] == 1
        assert [call["name"] for call in telemetry.calls] == [
            "CitedAnswerAgent.process",
            SPAN_NAME_ANSWER_ADDITION,
        ]
        assert _recorded_addition(telemetry) == {
            "input": QUERY,
            "operation": OP_ANSWER_ADDITION,
            "output": {
                "answer_so_far": SO_FAR,
                "lacking": LACKING,
                "items": FOUND_SINCE_TEXT.split("\n"),
                "sentences": [FILMED.model_dump()],
                "text": "Ana Ruiz filmed both clips. [1]",
                "missing": "when they were shot",
                "so_far": "stands",
                "check": CITED_ANSWER_CHECK_ACCEPTED,
            },
        }

    async def test_an_answer_with_nothing_so_far_is_a_whole_answer(self):
        """The whole-answer prompt and span, whatever ``lacking`` says."""
        requests: list = []
        telemetry = RecordingTelemetryManager()
        answer = _answer(("Day clip.", (1,)))
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent(telemetry).process(_input(lacking=LACKING))

        assert out == CitedAnswerOutput(
            sentences=[DAY], text="Day clip. [1]", missing="", so_far="stands"
        )
        assert requests[0]["messages"][1]["content"].startswith(
            f"[[ ## request ## ]]\n{QUERY}\n\n[[ ## items ## ]]\n{ITEMS_TEXT}\n\n"
        )
        assert [call["name"] for call in telemetry.calls] == [
            "CitedAnswerAgent.process",
            SPAN_NAME_CITED_ANSWER,
        ]
        assert sorted(_recorded_reply(telemetry)["output"]) == [
            "check",
            "items",
            "missing",
            "sentences",
            "text",
        ]

    async def test_items_that_contradict_the_answer_so_far_add_no_sentence(self):
        telemetry = RecordingTelemetryManager()
        answer = _addition(
            ("The first clip was shot at night.", (2,)),
            missing="who filmed the clips",
            so_far="contradicted",
        )
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            out = await _agent(telemetry).process(_adding())

        assert out == CitedAnswerOutput(
            sentences=[],
            text="",
            missing="who filmed the clips",
            so_far="contradicted",
        )
        assert _recorded_addition(telemetry)["output"] == {
            "answer_so_far": SO_FAR,
            "lacking": LACKING,
            "items": FOUND_SINCE_TEXT.split("\n"),
            "sentences": [{"text": "The first clip was shot at night.", "cites": [2]}],
            "text": "The first clip was shot at night. [2]",
            "missing": "who filmed the clips",
            "so_far": "contradicted",
            "check": CITED_ANSWER_CHECK_ACCEPTED,
        }

    async def test_new_items_that_add_nothing_give_no_sentence_and_what_is_missing(
        self,
    ):
        answer = _addition(missing="who filmed the clips")
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            out = await _agent().process(_adding())

        assert out == CitedAnswerOutput(
            sentences=[], text="", missing="who filmed the clips", so_far="stands"
        )

    @pytest.mark.parametrize(
        "written, check",
        [
            (
                [("Ana Ruiz filmed both.", (1,)), ("It was cold.", (3,))],
                "a sentence cites [3] outside the 2 items given: 'It was cold.'",
            ),
            ([], "the answer has no sentence and names nothing missing"),
        ],
    )
    async def test_an_addition_that_fails_the_check_raises_and_is_recorded(
        self, written, check
    ):
        """Item 3 would be one the answer so far was written from, not one
        of the two sent."""
        telemetry = RecordingTelemetryManager()
        with recorded_completion_lm(_addition(*written)) as lm, dspy.context(lm=lm):
            with pytest.raises(UncitedAnswerError) as raised:
                await _agent(telemetry).process(_adding())

        assert str(raised.value) == check
        sentences = [_sentence(text, *cites) for text, cites in written]
        assert _recorded_addition(telemetry)["output"] == {
            "answer_so_far": SO_FAR,
            "lacking": LACKING,
            "items": FOUND_SINCE_TEXT.split("\n"),
            "sentences": [sentence.model_dump() for sentence in sentences],
            "text": answer_text(sentences),
            "missing": "",
            "so_far": "stands",
            "check": check,
        }

    async def test_a_value_of_so_far_outside_its_two_raises(self):
        answer = _addition(("Ana Ruiz filmed both.", (1,)), so_far="unsure")
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError):
                await _agent().process(_adding())

    async def test_an_lm_that_is_down_raises(self):
        lm = dspy.LM(
            model="openai/dead",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
            timeout=3,
        )
        telemetry = RecordingTelemetryManager()
        with dspy.context(lm=lm):
            with pytest.raises(LMTransportError) as raised:
                await _agent(telemetry).process(_adding())

        assert str(raised.value) == (
            "[openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )
        assert [call["name"] for call in telemetry.calls] == [
            "CitedAnswerAgent.process"
        ]

    async def test_an_added_sentence_is_handed_over_once_the_answer_so_far_stands(
        self,
    ):
        """The writer goes on only when the sentence before it was handed
        over; nothing is handed over before it has said ``stands``."""
        handed: list = []
        arrived = threading.Event()
        seen_by_writer: list = []

        def answer(_request):
            yield '{"so_far": "sta'
            seen_by_writer.append(list(handed))
            yield 'nds", "sentences": [{"text": "Ana Ruiz filmed both clips.", '
            yield '"cites": [1]}'
            assert arrived.wait(10)
            seen_by_writer.append(list(handed))
            yield '], "missing": ""}'

        def on_sentence(sentence):
            handed.append(sentence)
            arrived.set()

        requests: list = []
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent().process(_adding(on_sentence=on_sentence))

        assert seen_by_writer == [[], [FILMED]]
        assert handed == [FILMED]
        assert out.sentences == [FILMED]
        assert [
            (
                request.get("stream"),
                request["response_format"]["json_schema"]["schema"]["required"],
            )
            for request in requests
        ] == [(True, ["so_far", "sentences", "missing"])]

    async def test_no_sentence_of_a_contradicted_answer_is_handed_over(self):
        handed: list = []
        answer = _addition(
            ("The first clip was shot at night.", (2,)), so_far="contradicted"
        )
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            out = await _agent().process(_adding(on_sentence=handed.append))

        assert handed == []
        assert (out.sentences, out.so_far) == ([], "contradicted")

    async def test_concurrent_additions_and_whole_answers_each_get_their_own(self):
        """Eight requests on one agent, all at the LM together, half of them
        additions: each is answered from the prompt its kind sends."""
        count = 8
        barrier = asyncio.Barrier(count)
        loop = asyncio.get_running_loop()

        def answer(request):
            asyncio.run_coroutine_threadsafe(barrier.wait(), loop).result(timeout=20)
            user = request["messages"][1]["content"]
            number = user.split("[1] video: clip ")[1].split(" ")[0]
            assert f"[[ ## request ## ]]\nrequest {number}\n" in user
            if "[[ ## answer_so_far ## ]]" in user:
                assert f"[[ ## answer_so_far ## ]]\nso far {number}\n" in user
                return _addition((f"Clip {number} adds snow.", (1,)))
            return _answer((f"Clip {number} shows snow.", (1,)))

        def task(n: int) -> CitedAnswerInput:
            adds = (
                {"answer_so_far": [f"so far {n}"], "lacking": "more"} if n % 2 else {}
            )
            return _input(
                query=f"request {n}",
                items=[FoundItem(source="video", title=f"clip {n} x")],
                **adds,
            )

        agent = _agent()
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            outs = await asyncio.gather(*(agent.process(task(n)) for n in range(count)))

        assert [out.text for out in outs] == [
            f"Clip {n} adds snow. [1]" if n % 2 else f"Clip {n} shows snow. [1]"
            for n in range(count)
        ]

    def test_the_agent_keeps_a_module_for_each_kind_of_answer(self):
        """The trained artefact is compiled for the whole-answer module, so
        the addition is a module of its own."""
        agent = _agent()
        assert (type(agent.answer_module), type(agent.addition_module)) == (
            CitedAnswerModule,
            AnswerAdditionModule,
        )
        assert [name for name, _ in agent.answer_module.named_predictors()] == [
            "writer"
        ]
        assert [name for name, _ in agent.addition_module.named_predictors()] == [
            "adder"
        ]


class TestAReaderOfAddedSentences:
    """``SentenceReader(adds=True)`` on a reply as far as it is written."""

    def _read(self, *responses: str) -> list:
        handed: list = []
        reader = SentenceReader(2, handed.append, adds=True)
        steps = []
        for response in responses:
            reader.read(response)
            steps.append(list(handed))
        return steps

    def test_a_sentence_waits_for_so_far_to_be_written_whole(self):
        assert self._read(
            '{"so_far": "stan',
            '{"so_far": "stands", ' + FILMED_JSON,
        ) == [[], [FILMED]]

    def test_sentences_written_before_so_far_wait_for_it(self):
        assert self._read(
            "{" + FILMED_JSON,
            "{" + FILMED_JSON + ', "missing": "", "so_far": "stands"}',
        ) == [[], [FILMED]]

    def test_a_contradicted_answer_hands_over_nothing(self):
        assert self._read('{"so_far": "contradicted", ' + FILMED_JSON + "}") == [[]]

    def test_a_whole_answer_is_handed_over_without_so_far(self):
        handed: list = []
        SentenceReader(2, handed.append).read("{" + FILMED_JSON)
        assert handed == [FILMED]

    def test_a_reply_written_as_one_line_hands_each_sentence_over_as_it_closes(self):
        """The served engine writes a schema-bound reply with no layout
        whitespace."""
        handed: list = []
        reader = SentenceReader(2, handed.append)
        steps = []
        for response in (
            '{"sentences":[{"text":"Ana Ruiz filmed both clips.","cites":[1]',
            '{"sentences":[{"text":"Ana Ruiz filmed both clips.","cites":[1]},'
            '{"text":"She cut them in May.","cites":[2,1]',
            '{"sentences":[{"text":"Ana Ruiz filmed both clips.","cites":[1]},'
            '{"text":"She cut them in May.","cites":[2,1]}],"missing":""}',
        ):
            reader.read(response)
            steps.append(list(handed))
        cut = _sentence("She cut them in May.", 1, 2)
        assert steps == [[], [FILMED], [FILMED, cut]]

    def test_an_added_reply_written_as_one_line_waits_for_so_far(self):
        assert self._read(
            '{"so_far":"stan',
            '{"so_far":"stands","sentences":[{"text":"Ana Ruiz filmed both '
            'clips.","cites":[1]}',
        ) == [[], [FILMED]]


def _trained_adder() -> AnswerAdditionModule:
    """An addition module as a compile leaves it: its own instructions and
    one worked addition."""
    module = AnswerAdditionModule()
    module.adder.signature = module.adder.signature.with_instructions(
        "Add as a ledger clerk would."
    )
    module.adder.demos = [
        dspy.Example(
            request="who paid the invoice",
            answer_so_far="The invoice was raised in March.",
            lacking="who paid it",
            items="[1] document: Ledger - Paid by Okoro Ltd.",
            so_far="stands",
            sentences=[{"text": "Okoro Ltd paid it.", "cites": [1]}],
            missing="",
        )
    ]
    return module


def _dispatched(module: dspy.Module) -> dict:
    return {"prompts": {COMPILED_MODULE_PROMPT_KEY: serialize_compiled_module(module)}}


class TestAnAdditionRunsOnItsTrainedArtefact:
    def test_the_artefact_is_held_under_a_name_of_its_own(self):
        assert ANSWER_ADDITION_ARTEFACT == "answer_addition"

    async def test_a_compiled_addition_module_shapes_the_addition(self):
        requests: list = []
        agent = _agent()
        agent.set_dispatched_artefact(_dispatched(_trained_adder()))
        answer = _addition(("Ana Ruiz filmed both clips.", (1,)))
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await agent.process(_adding())

        assert out.sentences == [FILMED]
        [request] = requests
        assert [message["role"] for message in request["messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert request["messages"][0]["content"].endswith(
            "In adhering to this structure, your objective is: \n"
            "        Add as a ledger clerk would."
        )
        assert request["messages"][1]["content"].startswith(
            "[[ ## request ## ]]\nwho paid the invoice\n\n"
            "[[ ## answer_so_far ## ]]\nThe invoice was raised in March.\n\n"
            "[[ ## lacking ## ]]\nwho paid it\n\n"
            "[[ ## items ## ]]\n[1] document: Ledger - Paid by Okoro Ltd."
        )
        assert json.loads(request["messages"][2]["content"]) == {
            "so_far": "stands",
            "sentences": [{"text": "Okoro Ltd paid it.", "cites": [1]}],
            "missing": "",
        }
        assert agent.addition_module.adder.demos == []

    async def test_the_writers_artefact_is_refused_by_an_addition(self):
        """A state compiled for the whole-answer module is no part of an
        addition: the call fails before any model is asked."""
        requests: list = []
        agent = _agent()
        agent.set_dispatched_artefact(_dispatched(CitedAnswerModule()))
        with recorded_completion_lm(_addition(), requests) as lm:
            with dspy.context(lm=lm), pytest.raises(ValueError) as raised:
                await agent.process(_adding())

        assert str(raised.value) == (
            "compiled module state was produced for "
            "cogniverse_agents.cited_answer_agent.CitedAnswerModule, not "
            "cogniverse_agents.cited_answer_agent.AnswerAdditionModule"
        )
        assert requests == []

    async def test_concurrent_additions_each_run_on_their_own_artefact(self):
        """Eight additions on one agent, half on the trained artefact, every
        one asked before any is answered."""
        count = 8
        asked = threading.Barrier(count)
        trained: dict = {}

        def answer(request):
            turn = request["messages"][-1]["content"]
            number = turn.split("[[ ## request ## ]]\nrequest ")[1][0]
            trained[number] = "ledger clerk" in request["messages"][0]["content"]
            asked.wait(timeout=20)
            return _addition((f"added {number}", (1,)))

        agent = _agent()

        async def add(number: int):
            agent.set_dispatched_artefact(
                _dispatched(_trained_adder()) if number % 2 else None
            )
            return await agent.process(_adding(query=f"request {number} asks"))

        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            outs = await asyncio.gather(*(add(number) for number in range(count)))

        assert [out.sentences[0].text for out in outs] == [
            f"added {number}" for number in range(count)
        ]
        assert trained == {str(number): bool(number % 2) for number in range(count)}


class TestARecordedAdditionHoldsItsWholeCall:
    async def test_the_record_asks_the_served_prompt_again(self):
        """What the span holds is every input the module took: fed back to
        the module it gives the prompt that was served."""
        served: list = []
        replayed: list = []
        telemetry = RecordingTelemetryManager()
        answer = _addition(("Ana Ruiz filmed both clips.", (1,)), missing="when")
        with recorded_completion_lm(answer, served) as lm, dspy.context(lm=lm):
            await _agent(telemetry).process(_adding(lacking=""))
        recorded = _recorded_addition(telemetry)

        with recorded_completion_lm(answer, replayed) as lm, dspy.context(lm=lm):
            again = AnswerAdditionModule()(
                request=recorded["input"],
                answer_so_far="\n".join(recorded["output"]["answer_so_far"]),
                lacking=recorded["output"]["lacking"],
                items="\n".join(recorded["output"]["items"]),
            )

        assert recorded["output"]["lacking"] == QUERY
        assert [request["messages"] for request in replayed] == [
            request["messages"] for request in served
        ]
        assert {
            "so_far": again.so_far,
            "sentences": [sentence.model_dump() for sentence in again.sentences],
            "missing": again.missing,
        } == {
            key: recorded["output"][key] for key in ("so_far", "sentences", "missing")
        }


class TestAnAnswerAddedToIsRecorded:
    KEPT = _sentence("A man shovels a driveway by day.", 1)
    ADDED = _sentence("A blizzard fills the night clip.", 2, 3)

    def test_the_record_is_a_written_answer_over_every_item(self):
        telemetry = RecordingTelemetryManager()

        record_answer_added_to(
            telemetry, "acme:prod", QUERY, ITEMS, [self.KEPT, self.ADDED], "who", 1
        )

        assert [call["name"] for call in telemetry.calls] == [SPAN_NAME_CITED_ANSWER]
        assert _recorded_reply(telemetry) == {
            "tenant_id": "acme:prod",
            "input": QUERY,
            "operation": OP_CITED_ANSWER,
            "output": {
                "items": ITEMS_TEXT.split("\n"),
                "sentences": [self.KEPT.model_dump(), self.ADDED.model_dump()],
                "text": (
                    "A man shovels a driveway by day. [1] "
                    "A blizzard fills the night clip. [2][3]"
                ),
                "missing": "who",
                "check": CITED_ANSWER_CHECK_ACCEPTED,
                "kept": 1,
            },
        }

    @pytest.mark.expects_telemetry_loss_warning
    def test_a_record_that_cannot_be_made_is_logged(self, caplog):
        record_answer_added_to(
            _AnswerSpanFails(), "acme:prod", QUERY, ITEMS, [self.KEPT], "", 1
        )

        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_agents.cited_answer_agent"
        ] == [
            "Failed to emit cited answer telemetry: tenant=acme:prod "
            "error=collector unreachable"
        ]

    def test_concurrent_records_each_hold_their_own_answer(self):
        """Eight tenants recorded at once on one telemetry manager."""
        telemetry = RecordingTelemetryManager()
        count = 8
        together = threading.Barrier(count)

        def record(number: int) -> None:
            together.wait(timeout=20)
            record_answer_added_to(
                telemetry,
                f"tenant{number}:prod",
                f"request {number}",
                ITEMS,
                [_sentence(f"kept {number}", 1), _sentence(f"added {number}", 2)],
                "",
                1,
            )

        threads = [threading.Thread(target=record, args=(n,)) for n in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert sorted(call["tenant_id"] for call in telemetry.calls) == [
            f"tenant{n}:prod" for n in range(count)
        ]
        assert sorted(
            (
                span.attributes["input.value"],
                json.loads(span.attributes["output.value"])["text"],
            )
            for span in telemetry.spans
        ) == [(f"request {n}", f"kept {n} [1] added {n} [2]") for n in range(count)]
