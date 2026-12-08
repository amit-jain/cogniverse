"""Worked examples for the answer writer, built from its recorded answers."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import dspy
import litellm
import pytest
from dspy.utils.exceptions import AdapterParseError, LMTransportError

from cogniverse_agents.cited_answer_agent import (
    CitedAnswerModule,
    CitedSentence,
    past_budget_reason,
)
from cogniverse_agents.optimizer import cited_answer_examples
from cogniverse_agents.optimizer.cited_answer_examples import (
    CHECK_UNPARSED_REPLY,
    EXAMPLE_MAX_CHARS,
    EXAMPLE_UNCITED_ITEM_CHARS,
    EXAMPLES_PER_SHAPE,
    AnswerPartsModule,
    JudgedPart,
    RecordedAnswer,
    WorkedExamples,
    answer_shown,
    answer_shown_first,
    answers_what_items_hold,
    example_chars,
    judged_parts,
    judgment,
    left_out,
    parts_value,
    pick_examples,
    recorded_answer,
    reply_value,
    states_unheld,
    teacher_answers_what_items_hold,
    worked_example,
    written_reply,
)
from cogniverse_core.agents.base import (
    load_compiled_module_state,
    serialize_compiled_module,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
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


def _part(asks: str, in_items: bool, answer: bool, teacher: bool) -> JudgedPart:
    return JudgedPart(asks, in_items, answer, teacher)


WHEN_DUE = _part("when the west fence is due", True, False, True)
STORED_WHEN_DUE = {
    "asks": "when the west fence is due",
    "in_items": True,
    "answer": False,
    "teacher": True,
}


class TestTheTeachersReply:
    """The teacher answers the same request from the same items and judges
    the request part by part; both ride on the recorded answer."""

    def _row(self, teacher, parts=(STORED_WHEN_DUE,)) -> dict:
        return {
            "value": {
                "items": list(ITEMS),
                "sentences": [],
                "missing": "When the west fence is due.",
                "check": CITED_ANSWER_CHECK_ACCEPTED,
                "teacher": teacher,
                "parts": list(parts),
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
            parts=(WHEN_DUE,),
        )
        assert left_out(answer.parts) == ("when the west fence is due",)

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

    @pytest.mark.parametrize("kept", ["teacher", "parts"])
    def test_a_reply_and_its_judged_parts_are_only_stored_together(self, kept):
        row = self._row(reply_value(PARTIAL))
        del row["value"]["parts" if kept == "teacher" else "teacher"]

        with pytest.raises(ValueError) as raised:
            recorded_answer("q", row)

        assert str(raised.value) == (
            "the recorded answer to 'q' holds the teacher's reply or the judged "
            "parts without the other"
        )

    @pytest.mark.parametrize(
        "parts",
        [
            "one part",
            [],
            ["when the west fence is due"],
            [{**STORED_WHEN_DUE, "answer": "no"}],
            [{**STORED_WHEN_DUE, "asks": 7}],
            [{k: v for k, v in STORED_WHEN_DUE.items() if k != "teacher"}],
            [{**STORED_WHEN_DUE, "first": True}],
        ],
    )
    def test_judged_parts_of_another_form_are_refused(self, parts):
        row = self._row(reply_value(PARTIAL))
        row["value"]["parts"] = parts

        with pytest.raises(ValueError) as raised:
            recorded_answer("q", row)

        assert str(raised.value) == "the judged parts of 'q' are not a list of parts"

    def test_judged_parts_are_stored_field_for_field_and_read_back(self):
        parts = (WHEN_DUE, _part("who repaired the north gate", False, True, False))

        stored = parts_value(parts)

        assert stored == [
            STORED_WHEN_DUE,
            {
                "asks": "who repaired the north gate",
                "in_items": False,
                "answer": True,
                "teacher": False,
            },
        ]
        row = self._row(reply_value(PARTIAL), stored)
        assert recorded_answer(PARTIAL.request, row).parts == parts


HELD_AND_STATED = _part("when the gate was repaired", True, True, True)
HELD_AND_LEFT_OUT = _part("how the two gates compare", True, False, True)
UNHELD_AND_STATED = _part("who repaired the gate", False, True, False)
UNHELD_AND_SILENT = _part("how tall the gate is", False, False, False)
TEACHER_MISSED = _part("when the fence is due", True, True, False)
TEACHER_UNHELD = _part("who painted the fence", False, False, True)


class TestWhatTheJudgedPartsSay:
    @pytest.mark.parametrize(
        "parts, out, unheld, right, words",
        [
            ((HELD_AND_STATED,), (), (), True, ""),
            ((UNHELD_AND_SILENT,), (), (), True, ""),
            ((HELD_AND_STATED, UNHELD_AND_SILENT), (), (), True, ""),
            (
                (HELD_AND_STATED, HELD_AND_LEFT_OUT),
                ("how the two gates compare",),
                (),
                False,
                "leaves out what the items hold: how the two gates compare",
            ),
            (
                (HELD_AND_STATED, UNHELD_AND_STATED),
                (),
                ("who repaired the gate",),
                False,
                "states what the items do not hold: who repaired the gate",
            ),
            (
                (
                    HELD_AND_LEFT_OUT,
                    UNHELD_AND_STATED,
                    _part("when the fence is due", True, False, False),
                ),
                ("how the two gates compare", "when the fence is due"),
                ("who repaired the gate",),
                False,
                "leaves out what the items hold: how the two gates compare; "
                "when the fence is due. states what the items do not hold: "
                "who repaired the gate",
            ),
        ],
    )
    def test_an_answer_is_right_when_it_states_what_the_items_hold_and_no_more(
        self, parts, out, unheld, right, words
    ):
        assert (
            left_out(parts),
            states_unheld(parts),
            answers_what_items_hold(parts),
            judgment(parts),
        ) == (out, unheld, right, words)

    def test_the_teachers_reply_is_judged_on_its_own_verdicts(self):
        verdicts = {
            name: (
                answers_what_items_hold(parts),
                teacher_answers_what_items_hold(parts),
            )
            for name, parts in {
                "both right": (HELD_AND_STATED, UNHELD_AND_SILENT),
                "answer short": (HELD_AND_STATED, HELD_AND_LEFT_OUT),
                "answer unheld": (HELD_AND_STATED, UNHELD_AND_STATED),
                "teacher short": (HELD_AND_STATED, TEACHER_MISSED),
                "teacher unheld": (HELD_AND_STATED, TEACHER_UNHELD),
            }.items()
        }

        assert verdicts == {
            "both right": (True, True),
            "answer short": (False, True),
            "answer unheld": (False, True),
            "teacher short": (True, False),
            "teacher unheld": (True, False),
        }


# Requests fixed by ``answer_shown_first``: the first shows the answer to the
# judge before the teacher's reply, the second after it.
ANSWER_FIRST = _answer(
    "when was the north gate repaired",
    (_sentence("The north gate was repaired on Tuesday.", 5),),
)
ANSWER_SECOND = _answer(
    "who repaired the north gate and when is the west fence due",
    (_sentence("The west fence is due in May.", 3),),
    missing="who repaired the north gate",
)


def _teacher_of(answer: RecordedAnswer) -> RecordedAnswer:
    return _answer(answer.request, missing="north gate repair crew")


def _judged(parts: list) -> str:
    return json.dumps({"parts": parts})


def _user_turn(request: dict) -> str:
    return request["messages"][-1]["content"]


class TestJudgingAnAnswerPartByPart:
    def test_which_answer_is_read_first_is_fixed_by_the_request(self):
        assert [
            answer_shown_first(answer.request)
            for answer in (ANSWER_FIRST, ANSWER_SECOND)
        ] == [True, False]

    def test_an_answer_is_shown_as_its_sentences_and_what_is_still_to_find(self):
        assert [
            answer_shown(answer) for answer in (ANSWERED, PARTIAL, UNANSWERED, REJECTED)
        ] == [
            "The north gate was repaired on Tuesday.\nStill to find: (nothing)",
            "The north gate was repaired on Tuesday.\n"
            "Still to find: who repaired the north gate",
            "(no sentence)\nStill to find: north gate height",
            "The north gate was repaired on Tuesday.\n"
            "Who repaired it is not in the items.\nStill to find: (nothing)",
        ]

    @pytest.mark.parametrize(
        "answer, first_text, second_text",
        [
            (
                ANSWER_FIRST,
                "The north gate was repaired on Tuesday.\nStill to find: (nothing)",
                "(no sentence)\nStill to find: north gate repair crew",
            ),
            (
                ANSWER_SECOND,
                "(no sentence)\nStill to find: north gate repair crew",
                "The west fence is due in May.\n"
                "Still to find: who repaired the north gate",
            ),
        ],
    )
    def test_the_verdicts_come_back_under_the_answer_they_were_given_for(
        self, answer, first_text, second_text
    ):
        requests: list = []
        reported = _judged(
            [
                {
                    "asks": "  when the   gate was repaired ",
                    "in_items": True,
                    "first": True,
                    "second": False,
                },
                {
                    "asks": "who repaired it",
                    "in_items": False,
                    "first": False,
                    "second": True,
                },
            ]
        )
        with recorded_completion_lm(reported, requests) as lm, dspy.context(lm=lm):
            parts = judged_parts(AnswerPartsModule(), answer, _teacher_of(answer))

        answer_is_first = answer is ANSWER_FIRST
        assert parts == (
            _part(
                "when the gate was repaired", True, answer_is_first, not answer_is_first
            ),
            _part("who repaired it", False, not answer_is_first, answer_is_first),
        )
        [request] = requests
        assert _user_turn(request) == (
            f"[[ ## request ## ]]\n{answer.request}\n\n"
            "[[ ## items ## ]]\n" + "\n".join(ITEMS) + "\n\n"
            f"[[ ## first_answer ## ]]\n{first_text}\n\n"
            f"[[ ## second_answer ## ]]\n{second_text}\n\n"
            "Respond with a JSON object in the following order of fields: `parts` "
            "(must be formatted as a valid Python list[PartOfRequest])."
        )
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["properties"] == {
            "parts": {
                "items": {"$ref": "#/$defs/PartOfRequest"},
                "title": "Parts",
                "type": "array",
            }
        }
        assert schema["$defs"]["PartOfRequest"]["required"] == [
            "asks",
            "in_items",
            "first",
            "second",
        ]

    def test_a_judge_that_names_no_part_is_refused(self):
        with recorded_completion_lm(_judged([])) as lm, dspy.context(lm=lm):
            with pytest.raises(ValueError) as raised:
                judged_parts(AnswerPartsModule(), ANSWERED, _teacher_of(ANSWERED))

        assert str(raised.value) == (
            "the judge named no part of 'when was the north gate repaired'"
        )

    def test_a_judge_answering_outside_its_schema_raises(self):
        with recorded_completion_lm("the answer is fine") as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError):
                judged_parts(AnswerPartsModule(), ANSWERED, _teacher_of(ANSWERED))

    def test_a_judge_endpoint_that_is_down_raises(self):
        lm = dspy.LM(
            model="openai/unreachable",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
        )

        with dspy.context(lm=lm), pytest.raises(LMTransportError) as raised:
            judged_parts(AnswerPartsModule(), ANSWERED, _teacher_of(ANSWERED))

        assert str(raised.value) == (
            "[openai/unreachable] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )

    def test_answers_judged_at_once_each_get_their_own_verdicts(self):
        def judge_reply(body: dict) -> str:
            request = _user_turn(body).split("\n")[1]
            held = request == ANSWER_FIRST.request
            return _judged(
                [
                    {
                        "asks": request,
                        "in_items": held,
                        "first": held,
                        "second": not held,
                    }
                ]
            )

        barrier = threading.Barrier(8)
        results: dict = {}

        with recorded_completion_lm(judge_reply) as lm:

            def judge_one(index: int, answer: RecordedAnswer) -> None:
                barrier.wait(timeout=30)
                with dspy.context(lm=lm):
                    results[index] = judged_parts(
                        AnswerPartsModule(), answer, _teacher_of(answer)
                    )

            threads = [
                threading.Thread(
                    target=judge_one,
                    args=(index, ANSWER_SECOND if index % 2 else ANSWER_FIRST),
                )
                for index in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)

        assert results == {
            index: (
                (_part(ANSWER_SECOND.request, False, True, False),)
                if index % 2
                else (_part(ANSWER_FIRST.request, True, True, False),)
            )
            for index in range(8)
        }


JUDGED_RECORDING = (
    Path(__file__).resolve().parents[1] / "data" / "cited_answer_judged.json"
)


def _recorded_cases() -> list:
    return json.loads(JUDGED_RECORDING.read_text())


def _as_row(case: dict) -> dict:
    return {
        "value": {
            "items": case["items"],
            **case["answer"],
            "teacher": case["teacher"],
            "parts": case["parts"],
        }
    }


class TestTheRecordedJudgedAnswers:
    """Two answers the served writer gave on the test corpus, the teacher's
    reply to each and the parts the teacher judged, recorded from the real
    bridge. Re-record with the live judge test's inputs when the judge's
    prompt changes."""

    def test_the_recording_holds_two_answers_in_the_stored_form(self):
        cases = _recorded_cases()

        assert len(cases) == 2
        reply_fields = set(reply_value(ANSWERED))
        part_fields = {field.name for field in dataclasses.fields(JudgedPart)}
        assert [
            (
                set(case),
                set(case["answer"]),
                set(case["teacher"]),
                {frozenset(part) for part in case["parts"]},
            )
            for case in cases
        ] == [
            (
                {"request", "items", "answer", "teacher", "parts"},
                reply_fields,
                reply_fields,
                {frozenset(part_fields)},
            )
        ] * 2
        assert [len(case["items"]) for case in cases] == [10, 13]
        assert [len(case["parts"]) for case in cases] == [3, 2]

    def test_it_covers_both_orders_and_an_unheld_part(self):
        answers = [
            recorded_answer(case["request"], _as_row(case))
            for case in _recorded_cases()
        ]

        assert [answer_shown_first(answer.request) for answer in answers] == [
            True,
            False,
        ]
        assert [
            [(part.in_items, part.answer, part.teacher) for part in answer.parts]
            for answer in answers
        ] == [
            [(True, True, True), (True, True, True), (True, False, True)],
            [(False, False, False), (True, False, True)],
        ]
        assert [(answer.accepted, answer.teacher.accepted) for answer in answers] == [
            (True, True),
            (True, True),
        ]

    def test_each_recorded_answer_reads_as_the_judgment_it_was_given(self):
        answers = [
            recorded_answer(case["request"], _as_row(case))
            for case in _recorded_cases()
        ]

        assert [
            (
                answer.request,
                judgment(answer.parts),
                teacher_answers_what_items_hold(answer.parts),
            )
            for answer in answers
        ] == [
            (
                "compare the port the Telegram webhook uses with the web client's "
                "default port",
                "leaves out what the items hold: A comparison of the two ports "
                "(how they relate or differ)",
                True,
            ),
            (
                "explain how old serving blobs are moved into ring slots and what "
                "happens when a workflow id is reused",
                "leaves out what the items hold: Explain what happens when a "
                "workflow id is reused",
                True,
            ),
        ]

    def test_the_recorded_verdicts_replay_through_the_judge(self):
        for case in _recorded_cases():
            answer = recorded_answer(case["request"], _as_row(case))
            first_is_answer = answer_shown_first(answer.request)
            reported = _judged(
                [
                    {
                        "asks": part["asks"],
                        "in_items": part["in_items"],
                        "first": part["answer" if first_is_answer else "teacher"],
                        "second": part["teacher" if first_is_answer else "answer"],
                    }
                    for part in case["parts"]
                ]
            )
            requests: list = []
            with recorded_completion_lm(reported, requests) as lm:
                with dspy.context(lm=lm):
                    parts = judged_parts(AnswerPartsModule(), answer, answer.teacher)

            assert parts == answer.parts
            [request] = requests
            shown = (answer_shown(answer), answer_shown(answer.teacher))
            first, second = shown if first_is_answer else shown[::-1]
            assert (
                f"[[ ## first_answer ## ]]\n{first}\n\n"
                f"[[ ## second_answer ## ]]\n{second}\n\n"
            ) in _user_turn(request)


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


GATE_REPLY = _reply([{"text": "The north gate was repaired on Tuesday.", "cites": [5]}])
GATE_ANSWER = (_sentence("The north gate was repaired on Tuesday.", 5),)


@contextmanager
def _writer_taking(seconds_for: Callable[[str], float]) -> Iterator[Any]:
    """A writer endpoint that waits ``seconds_for(request)`` before it answers
    the gate repair, bound as the LM serving binds it. One reply is written
    first, so a budget is spent on writing and not on the LM's first call."""

    def reply(body: dict) -> str:
        request = body["messages"][-1]["content"].split("\n")[1]
        time.sleep(0.0 if request == "warm" else seconds_for(request))
        return GATE_REPLY

    stub = serve_llm_endpoint(model="stub-writer", reply=reply)
    try:
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model="openai/stub-writer", api_base=stub.api_base, num_retries=0
            )
        )
        with dspy.context(lm=lm):
            written_reply(CitedAnswerModule(), "warm", ITEMS)
        stub.received.clear()
        yield stub, lm
    finally:
        stub.close()


class TestAWrittenReplyWithinABudget:
    def test_a_reply_not_written_within_the_budget_is_recorded_as_serving_reports_it(
        self,
    ):
        with _writer_taking(lambda request: 3.0) as (stub, lm), dspy.context(lm=lm):
            started = time.monotonic()
            reply = written_reply(CitedAnswerModule(), "when", ITEMS, budget_s=0.5)
            waited = time.monotonic() - started

        assert reply == RecordedAnswer("when", ITEMS, (), "", "no answer within 0.5 s")
        assert reply.check == past_budget_reason(0.5)
        assert reply.accepted is False
        # It stopped waiting at the budget and sent nothing after it.
        assert waited < 2.0
        assert len(stub.posted("/v1/chat/completions")) == 1

    def test_a_reply_written_within_the_budget_is_checked_as_served(self):
        with _writer_taking(lambda request: 0.2) as (stub, lm), dspy.context(lm=lm):
            reply = written_reply(CitedAnswerModule(), "when", ITEMS, budget_s=5.0)

        assert reply == RecordedAnswer(
            "when", ITEMS, GATE_ANSWER, "", CITED_ANSWER_CHECK_ACCEPTED
        )

    def test_with_no_budget_a_slow_reply_is_waited_for(self):
        with _writer_taking(lambda request: 1.5) as (stub, lm), dspy.context(lm=lm):
            reply = written_reply(CitedAnswerModule(), "when", ITEMS)

        assert reply == RecordedAnswer(
            "when", ITEMS, GATE_ANSWER, "", CITED_ANSWER_CHECK_ACCEPTED
        )

    @pytest.mark.parametrize("budget_s", [5.0, None])
    def test_an_endpoint_that_is_down_raises_and_is_not_recorded_as_slow(
        self, budget_s
    ):
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model="openai/unreachable",
                api_base="http://127.0.0.1:9/v1",
                num_retries=0,
            )
        )

        with dspy.context(lm=lm), pytest.raises(litellm.InternalServerError) as raised:
            written_reply(CitedAnswerModule(), "when", ITEMS, budget_s=budget_s)

        assert str(raised.value) == (
            "litellm.InternalServerError: InternalServerError: "
            "OpenAIException - Connection error."
        )

    def test_replies_written_at_once_each_keep_their_own_budget(self):
        """Slow requests get 1 s and take 3 s; steady ones get 5 s and take
        1.5 s. A deadline shared between them would stop the steady ones or
        let the slow ones run."""
        budgets = {"slow": 1.0, "steady": 5.0}
        requests = [f"{kind} {n}" for kind in budgets for n in range(3)]
        barrier = threading.Barrier(len(requests))
        replies: dict = {}

        with _writer_taking(
            lambda request: 3.0 if request.startswith("slow") else 1.5
        ) as (stub, lm):

            def write(request: str) -> None:
                barrier.wait(timeout=10)
                with dspy.context(lm=lm):
                    replies[request] = written_reply(
                        CitedAnswerModule(),
                        request,
                        ITEMS,
                        budget_s=budgets[request.split()[0]],
                    )

            started = time.monotonic()
            threads = [
                threading.Thread(target=write, args=(request,)) for request in requests
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            waited = time.monotonic() - started

        assert replies == {
            request: (
                RecordedAnswer(request, ITEMS, (), "", "no answer within 1 s")
                if request.startswith("slow")
                else RecordedAnswer(
                    request, ITEMS, GATE_ANSWER, "", CITED_ANSWER_CHECK_ACCEPTED
                )
            )
            for request in requests
        }
        # The slow replies were given up on at their budget, not waited for.
        assert waited < 2.8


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
    ) == (2, 4000, 2, 200, ("answered", "partial", "unanswered"))
