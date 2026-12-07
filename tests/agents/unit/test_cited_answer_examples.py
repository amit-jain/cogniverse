"""Worked examples for the answer writer, built from its recorded answers."""

from __future__ import annotations

import json
import threading

import dspy
import pytest
from dspy.utils.exceptions import LMTransportError

from cogniverse_agents.cited_answer_agent import CitedAnswerModule, CitedSentence
from cogniverse_agents.optimizer import cited_answer_examples
from cogniverse_agents.optimizer.cited_answer_examples import (
    CHECK_UNPARSED_REPLY,
    EXAMPLE_MAX_CHARS,
    EXAMPLE_UNCITED_ITEM_CHARS,
    EXAMPLES_PER_SHAPE,
    RecordedAnswer,
    WorkedExamples,
    answers_more,
    example_chars,
    pick_examples,
    recorded_answer,
    reply_value,
    worked_example,
    written_reply,
)
from cogniverse_core.agents.base import (
    load_compiled_module_state,
    serialize_compiled_module,
)
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from tests.utils.recorded_endpoints import recorded_completion_lm

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

LONG_ROTA = "Imran works Mondays. " * 20
ITEMS = (
    "[1] document: Staff rota - " + LONG_ROTA.strip(),
    "[2] video: Yard tour - A guide walks the yard.",
    "[3] document: Fence notes - The west fence is due in May.",
    "[4] document: Paint order - Two tins of green paint arrived.",
    "[5] document: Gate log - The north gate was repaired on Tuesday.",
)
REJECTED_CHECK = "a sentence cites no item: 'Who repaired it is not in the items.'"


def _sentence(text: str, *cites: int) -> CitedSentence:
    return CitedSentence(text=text, cites=list(cites))


def _answer(
    request: str,
    sentences: tuple = (),
    missing: str = "",
    check: str = CITED_ANSWER_CHECK_ACCEPTED,
    items: tuple = ITEMS,
) -> RecordedAnswer:
    return RecordedAnswer(request, items, tuple(sentences), missing, check)


ANSWERED = _answer(
    "when was the north gate repaired",
    (_sentence("The north gate was repaired on Tuesday.", 5),),
)
PARTIAL = _answer(
    "when was the north gate repaired and who repaired it",
    (_sentence("The north gate was repaired on Tuesday.", 5),),
    missing="who repaired the north gate",
)
UNANSWERED = _answer("how tall is the north gate", missing="north gate height")
REJECTED = _answer(
    "who repaired the north gate",
    (
        _sentence("The north gate was repaired on Tuesday.", 5),
        _sentence("Who repaired it is not in the items."),
    ),
    check=REJECTED_CHECK,
)


class TestARecordedAnswer:
    def test_its_shape_is_read_from_its_sentences_and_what_is_missing(self):
        assert [answer.shape for answer in (ANSWERED, PARTIAL, UNANSWERED)] == [
            "answered",
            "partial",
            "unanswered",
        ]

    def test_it_is_accepted_only_on_the_accepted_check(self):
        assert [answer.accepted for answer in (ANSWERED, REJECTED)] == [True, False]

    def test_its_uncited_sentences_are_the_ones_written_with_no_citation(self):
        assert REJECTED.uncited == ("Who repaired it is not in the items.",)
        assert ANSWERED.uncited == ()

    def test_a_trigger_row_is_read_back_as_the_answer_it_recorded(self):
        row = {
            "results": [],
            "value": {
                "items": list(ITEMS),
                "sentences": [
                    {"text": "The north gate was repaired on Tuesday.", "cites": [5]},
                    {"text": "Who repaired it is not in the items.", "cites": []},
                ],
                "text": "The north gate was repaired on Tuesday. [5] Who repaired "
                "it is not in the items. ",
                "missing": "",
                "check": REJECTED_CHECK,
            },
        }

        assert recorded_answer("who repaired the north gate", row) == REJECTED

    @pytest.mark.parametrize(
        "output, message",
        [
            ({"results": []}, "the row for 'q' holds no recorded answer"),
            (
                {"value": {"items": ["[1] a"], "sentences": []}},
                "the recorded answer to 'q' lacks ['check']",
            ),
            (
                {"value": {"items": [], "sentences": [], "check": "accepted"}},
                "the recorded answer to 'q' lacks ['items']",
            ),
            (
                {"value": {"summary": "a summary"}},
                "the recorded answer to 'q' lacks ['items', 'sentences', 'check']",
            ),
        ],
    )
    def test_a_row_that_holds_no_answer_is_refused(self, output, message):
        with pytest.raises(ValueError) as raised:
            recorded_answer("q", output)

        assert str(raised.value) == message


class TestTheTeachersReply:
    """The teacher answers the same request from the same items; its reply
    rides on the recorded answer."""

    def _row(self, teacher) -> dict:
        return {
            "value": {
                "items": list(ITEMS),
                "sentences": [],
                "missing": "When the west fence is due.",
                "check": CITED_ANSWER_CHECK_ACCEPTED,
                "teacher": teacher,
            }
        }

    def test_a_row_holding_the_teachers_reply_is_read_back_with_it(self):
        teacher = {
            "sentences": [{"text": "The west fence is due in May.", "cites": [3]}],
            "missing": "",
            "check": CITED_ANSWER_CHECK_ACCEPTED,
        }

        answer = recorded_answer("when is the west fence due", self._row(teacher))

        assert answer == RecordedAnswer(
            "when is the west fence due",
            ITEMS,
            (),
            "When the west fence is due.",
            CITED_ANSWER_CHECK_ACCEPTED,
            teacher=RecordedAnswer(
                "when is the west fence due",
                ITEMS,
                (_sentence("The west fence is due in May.", 3),),
                "",
                CITED_ANSWER_CHECK_ACCEPTED,
            ),
        )
        assert answer.short_of_teacher is True

    def test_a_reply_is_stored_as_its_sentences_what_is_missing_and_its_check(self):
        assert [reply_value(answer) for answer in (PARTIAL, REJECTED)] == [
            {
                "sentences": [
                    {"text": "The north gate was repaired on Tuesday.", "cites": [5]}
                ],
                "missing": "who repaired the north gate",
                "check": CITED_ANSWER_CHECK_ACCEPTED,
            },
            {
                "sentences": [
                    {"text": "The north gate was repaired on Tuesday.", "cites": [5]},
                    {"text": "Who repaired it is not in the items.", "cites": []},
                ],
                "missing": "",
                "check": REJECTED_CHECK,
            },
        ]
        stored = self._row(reply_value(PARTIAL))
        assert recorded_answer(PARTIAL.request, stored).teacher == PARTIAL

    @pytest.mark.parametrize(
        "teacher, message",
        [
            ("a reply", "the teacher's reply to 'q' is not an object"),
            (
                {"sentences": [], "missing": ""},
                "the teacher's reply to 'q' lacks ['check']",
            ),
            (
                {"missing": "", "check": 3},
                "the teacher's reply to 'q' lacks ['sentences', 'check']",
            ),
        ],
    )
    def test_a_teachers_reply_of_another_form_is_refused(self, teacher, message):
        with pytest.raises(ValueError) as raised:
            recorded_answer("q", self._row(teacher))

        assert str(raised.value) == message

    def test_an_accepted_reply_of_a_fuller_shape_answers_more(self):
        grid = {
            (a.shape if a.accepted else "rejected", b.shape): answers_more(a, b)
            for a in (ANSWERED, PARTIAL, UNANSWERED, REJECTED)
            for b in (ANSWERED, PARTIAL, UNANSWERED)
        }

        assert grid == {
            ("answered", "answered"): False,
            ("answered", "partial"): True,
            ("answered", "unanswered"): True,
            ("partial", "answered"): False,
            ("partial", "partial"): False,
            ("partial", "unanswered"): True,
            ("unanswered", "answered"): False,
            ("unanswered", "partial"): False,
            ("unanswered", "unanswered"): False,
            ("rejected", "answered"): False,
            ("rejected", "partial"): False,
            ("rejected", "unanswered"): False,
        }

    def test_an_answer_is_short_only_of_a_teacher_that_answered_more(self):
        def short(answer: RecordedAnswer, teacher) -> bool:
            return RecordedAnswer(
                answer.request,
                answer.items,
                answer.sentences,
                answer.missing,
                answer.check,
                teacher=teacher,
            ).short_of_teacher

        assert [
            short(UNANSWERED, None),
            short(UNANSWERED, PARTIAL),
            short(PARTIAL, ANSWERED),
            short(PARTIAL, PARTIAL),
            short(ANSWERED, UNANSWERED),
            short(UNANSWERED, REJECTED),
        ] == [False, True, True, False, False, False]


class TestAWorkedExample:
    def test_it_keeps_the_cited_items_whole_and_two_uncited_ones_cut(self):
        example = worked_example(PARTIAL)

        assert example.toDict() == {
            "request": "when was the north gate repaired and who repaired it",
            "items": (
                "[1] "
                + ("document: Staff rota - " + LONG_ROTA)[:EXAMPLE_UNCITED_ITEM_CHARS]
                + "\n[2] video: Yard tour - A guide walks the yard."
                "\n[3] document: Gate log - The north gate was repaired on Tuesday."
            ),
            "sentences": [
                {"text": "The north gate was repaired on Tuesday.", "cites": [3]}
            ],
            "missing": "who repaired the north gate",
        }
        assert example.inputs().toDict().keys() == {"request", "items"}
        assert EXAMPLE_UNCITED_ITEM_CHARS == 200

    def test_an_answer_citing_several_items_keeps_each_under_its_new_number(self):
        answer = _answer(
            "what arrived and what is due",
            (
                _sentence("Two tins of green paint arrived.", 4),
                _sentence("The west fence is due in May.", 3, 4),
            ),
        )

        example = worked_example(answer)

        assert example["items"].splitlines()[2:] == [
            "[3] document: Fence notes - The west fence is due in May.",
            "[4] document: Paint order - Two tins of green paint arrived.",
        ]
        assert example["sentences"] == [
            {"text": "Two tins of green paint arrived.", "cites": [4]},
            {"text": "The west fence is due in May.", "cites": [3, 4]},
        ]

    def test_an_unanswered_example_holds_two_cut_items_and_no_sentence(self):
        example = worked_example(UNANSWERED)

        assert example["items"].splitlines() == [
            "[1] " + ("document: Staff rota - " + LONG_ROTA)[:200],
            "[2] video: Yard tour - A guide walks the yard.",
        ]
        assert (example["sentences"], example["missing"]) == ([], "north gate height")

    def test_a_rejected_answer_is_no_example(self):
        with pytest.raises(ValueError) as raised:
            worked_example(REJECTED)

        assert str(raised.value) == (
            "only an accepted answer is an example; this one's check was "
            f"{REJECTED_CHECK!r}"
        )

    def test_its_size_counts_the_request_the_items_and_the_answer(self):
        example = worked_example(UNANSWERED)

        assert example_chars(example) == (
            len("how tall is the north gate")
            + len(example["items"])
            + len("[]")
            + len("north gate height")
        )


def _sized(request: str, chars: int, shape: str) -> RecordedAnswer:
    """An accepted answer of ``shape`` whose one cited item is ``chars`` long."""
    item = ("[1] document: Note - " + "w" * chars,)
    if shape == "unanswered":
        return _answer(request, missing="what is needed", items=item)
    return _answer(
        request,
        (_sentence("The note says w.", 1),),
        missing="the rest" if shape == "partial" else "",
        items=item,
    )


class TestPickingExamples:
    def test_the_smallest_of_each_shape_are_picked_one_shape_in_turn(self):
        accepted = [
            _sized("answered large", 900, "answered"),
            _sized("partial small", 100, "partial"),
            _sized("answered small", 100, "answered"),
            _sized("answered middle", 400, "answered"),
            _sized("partial large", 800, "partial"),
            _sized("partial middle", 300, "partial"),
            _sized("unanswered only", 50, "unanswered"),
        ]

        picked = pick_examples(accepted)

        assert EXAMPLES_PER_SHAPE == 2
        assert [example["request"] for example in picked.in_order()] == [
            "answered small",
            "partial small",
            "unanswered only",
            "answered middle",
            "partial middle",
        ]
        assert picked.counts() == {"answered": 2, "partial": 2, "unanswered": 1}
        assert picked.has_room() is True

    def test_an_answer_over_the_size_limit_is_never_picked(self):
        just_inside = _sized("fits", 1, "answered")
        overhead = example_chars(worked_example(just_inside)) - 1
        fits = _sized("fits", EXAMPLE_MAX_CHARS - overhead, "answered")
        too_large = _sized("over", EXAMPLE_MAX_CHARS - overhead + 1, "answered")

        picked = pick_examples([too_large, fits])

        assert example_chars(worked_example(fits)) == EXAMPLE_MAX_CHARS
        assert example_chars(worked_example(too_large)) == EXAMPLE_MAX_CHARS + 1
        assert [example["request"] for example in picked.in_order()] == ["fits"]

    def test_a_rejected_answer_and_a_repeated_request_are_never_picked(self):
        picked = pick_examples(
            [
                REJECTED,
                _sized("asked twice", 10, "answered"),
                _sized("asked twice", 20, "answered"),
                _sized("asked twice", 30, "partial"),
            ]
        )

        assert [example["request"] for example in picked.in_order()] == ["asked twice"]
        assert picked.counts() == {"answered": 1, "partial": 0, "unanswered": 0}

    def test_an_offer_reports_whether_it_was_taken(self):
        picked = WorkedExamples()

        taken = [
            picked.offer(_sized("first", 10, "unanswered")),
            picked.offer(_sized("second", 10, "unanswered")),
            picked.offer(_sized("third", 10, "unanswered")),
            picked.offer(REJECTED),
        ]

        assert taken == [True, True, False, False]
        assert picked.counts() == {"answered": 0, "partial": 0, "unanswered": 2}

    def test_no_room_is_left_once_every_shape_is_full(self):
        picked = pick_examples(
            [
                _sized(f"{shape} {n}", 10 + n, shape)
                for shape in ("answered", "partial", "unanswered")
                for n in range(3)
            ]
        )

        assert picked.has_room() is False
        assert len(picked.in_order()) == 6


def _reply(sentences: list, missing: str = "") -> str:
    return json.dumps({"sentences": sentences, "missing": missing})


class TestAWrittenReply:
    def test_an_accepted_reply_holds_the_checked_sentences(self):
        answer = _reply([{"text": "  The gate was   repaired. ", "cites": [5, 5, 2]}])
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            reply = written_reply(CitedAnswerModule(), "when", ITEMS)

        assert reply == RecordedAnswer(
            "when",
            ITEMS,
            (_sentence("The gate was repaired.", 2, 5),),
            "",
            CITED_ANSWER_CHECK_ACCEPTED,
        )

    @pytest.mark.parametrize(
        "sentences, missing, check",
        [
            (
                [{"text": "Who repaired it is not in the items.", "cites": []}],
                "",
                REJECTED_CHECK,
            ),
            (
                [{"text": "It was repaired.", "cites": [9]}],
                "who",
                "a sentence cites [9] outside the 5 items given: 'It was repaired.'",
            ),
            ([], "", "the answer has no sentence and names nothing missing"),
        ],
    )
    def test_a_rejected_reply_holds_what_was_written_and_why(
        self, sentences, missing, check
    ):
        with recorded_completion_lm(_reply(sentences, missing)) as lm:
            with dspy.context(lm=lm):
                reply = written_reply(CitedAnswerModule(), "who", ITEMS)

        assert reply == RecordedAnswer(
            "who",
            ITEMS,
            tuple(CitedSentence(**sentence) for sentence in sentences),
            missing,
            check,
        )
        assert reply.accepted is False

    def test_a_reply_outside_the_schema_is_recorded_as_no_answer(self):
        with recorded_completion_lm("not an answer") as lm, dspy.context(lm=lm):
            reply = written_reply(CitedAnswerModule(), "who", ITEMS)

        assert reply == RecordedAnswer("who", ITEMS, (), "", CHECK_UNPARSED_REPLY)

    def test_an_endpoint_that_is_down_raises(self):
        lm = dspy.LM(
            model="openai/unreachable",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
        )

        with dspy.context(lm=lm), pytest.raises(LMTransportError) as raised:
            written_reply(CitedAnswerModule(), "who", ITEMS)

        assert str(raised.value) == (
            "[openai/unreachable] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )


EXAMPLE_TURN = [
    {
        "role": "user",
        "content": (
            "[[ ## request ## ]]\n"
            "how tall is the north gate\n\n"
            "[[ ## items ## ]]\n"
            "[1] " + ("document: Staff rota - " + LONG_ROTA)[:200] + "\n"
            "[2] video: Yard tour - A guide walks the yard."
        ),
    },
    {
        "role": "assistant",
        "content": '{\n  "sentences": [],\n  "missing": "north gate height"\n}',
    },
    {
        "role": "user",
        "content": (
            "[[ ## request ## ]]\n"
            "when was the north gate repaired and who repaired it\n\n"
            "[[ ## items ## ]]\n"
            "[1] " + ("document: Staff rota - " + LONG_ROTA)[:200] + "\n"
            "[2] video: Yard tour - A guide walks the yard.\n"
            "[3] document: Gate log - The north gate was repaired on Tuesday."
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{\n  "sentences": [\n    {\n'
            '      "text": "The north gate was repaired on Tuesday.",\n'
            '      "cites": [\n        3\n      ]\n    }\n  ],\n'
            '  "missing": "who repaired the north gate"\n}'
        ),
    },
]


def _writer_with_examples() -> CitedAnswerModule:
    module = CitedAnswerModule()
    module.writer.demos = [worked_example(UNANSWERED), worked_example(PARTIAL)]
    return module


class TestExamplesInTheWritersPrompt:
    def test_each_example_is_a_request_turn_and_the_answer_given(self):
        requests: list = []
        with recorded_completion_lm(_reply([]), requests) as lm, dspy.context(lm=lm):
            written_reply(_writer_with_examples(), "who", ITEMS)

        [request] = requests
        assert request["messages"][1:5] == EXAMPLE_TURN
        assert [message["role"] for message in request["messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]

    def test_a_published_writer_sends_the_prompt_it_was_scored_with(self):
        scored = _writer_with_examples()
        served = CitedAnswerModule()
        load_compiled_module_state(served, serialize_compiled_module(scored))

        requests: list = []
        with recorded_completion_lm(_reply([]), requests) as lm, dspy.context(lm=lm):
            written_reply(scored, "who", ITEMS)
            written_reply(served, "who", ITEMS)

        assert requests[1]["messages"] == requests[0]["messages"]
        assert requests[1]["messages"][1:5] == EXAMPLE_TURN

    def test_writers_loaded_at_once_each_send_only_their_own_examples(self):
        payloads = []
        for answer in (UNANSWERED, PARTIAL, ANSWERED, UNANSWERED):
            module = CitedAnswerModule()
            module.writer.demos = [worked_example(answer)]
            payloads.append((answer.request, serialize_compiled_module(module)))
        barrier = threading.Barrier(len(payloads))
        requests: list = []
        failures: list = []

        def serve(payload: str) -> None:
            try:
                module = CitedAnswerModule()
                barrier.wait(timeout=10)
                load_compiled_module_state(module, payload)
                with dspy.context(lm=lm):
                    written_reply(module, "who", ITEMS)
            except BaseException as exc:  # noqa: BLE001 - reported by the assert
                failures.append(exc)

        with recorded_completion_lm(_reply([]), requests) as lm:
            threads = [
                threading.Thread(target=serve, args=(payload,))
                for _, payload in payloads
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

        assert failures == []
        assert sorted(
            request["messages"][1]["content"].split("\n")[1] for request in requests
        ) == sorted(request for request, _ in payloads)
        assert [len(request["messages"]) for request in requests] == [4] * 4


def test_the_example_limits_are_the_ones_the_module_declares():
    assert (
        cited_answer_examples.EXAMPLES_PER_SHAPE,
        cited_answer_examples.EXAMPLE_MAX_CHARS,
        cited_answer_examples.EXAMPLE_UNCITED_ITEMS,
        cited_answer_examples.EXAMPLE_UNCITED_ITEM_CHARS,
        cited_answer_examples.ANSWER_SHAPES,
    ) == (2, 2000, 2, 200, ("answered", "partial", "unanswered"))
