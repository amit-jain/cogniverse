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
    ANSWER_ITEM_TEXT_CHARS,
    CitedAnswerAgent,
    CitedAnswerDeps,
    CitedAnswerInput,
    CitedAnswerOutput,
    CitedSentence,
    UncitedAnswerError,
    answer_text,
    checked_sentences,
)
from cogniverse_agents.search_plan_agent import FoundItem
from cogniverse_foundation.config.routed_lm import RoutedLM
from cogniverse_foundation.config.semantic_router import create_routed_lm
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SemanticRouterConfig,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_CITED_ANSWER
from cogniverse_foundation.telemetry.span_contract import (
    CITED_ANSWER_CHECK_ACCEPTED,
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
            "budget_s",
            "items",
            "query",
            "tenant_id",
        ]
        assert sorted(_input(on_sentence=print).model_dump()) == [
            "budget_s",
            "items",
            "query",
            "tenant_id",
        ]
