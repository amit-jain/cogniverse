"""The answer writer's step of a triggered optimization run: how a reply is
scored against a recorded answer, how the writer's examples are filled from
its rewrites of rejected answers, and how they are cut to the served window.
"""

from __future__ import annotations

import json

import dspy
import pandas as pd
import pytest

from cogniverse_agents.cited_answer_agent import CitedAnswerModule, CitedSentence
from cogniverse_agents.optimizer.cited_answer_examples import (
    JudgedPart,
    RecordedAnswer,
    worked_example,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.token_budget import ContextWindowUnavailableError
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from cogniverse_runtime.optimization_cli import (
    CITED_ANSWER,
    TEACHER_EXAMPLE_MIN_SCORE,
    AnswerProbe,
    _fit_writer_examples,
    _probe_set_score,
    _recorded_answers,
    _writer_with_examples,
    _written_answer_score,
)
from cogniverse_runtime.quality_monitor import AgentType
from tests.utils.llm_endpoint_stub import serve_llm_endpoint, stub_token_count
from tests.utils.recorded_endpoints import recorded_completion_lm

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

ITEMS = (
    "[1] document: Gate log - The north gate was repaired on Tuesday.",
    "[2] document: Fence notes - The west fence is due in May.",
)
UNCITED = "Who repaired the gate is not in the items."
REJECTED_CHECK = f"a sentence cites no item: '{UNCITED}'"


def _sentence(text: str, *cites: int) -> CitedSentence:
    return CitedSentence(text=text, cites=list(cites))


def _answer(request, sentences=(), missing="", check=CITED_ANSWER_CHECK_ACCEPTED):
    return RecordedAnswer(request, ITEMS, tuple(sentences), missing, check)


ACCEPTED = _answer("when was the gate repaired", (_sentence("On Tuesday.", 1),))
UNANSWERED = _answer("how tall is the gate", missing="gate height")
REJECTED = _answer(
    "who repaired the gate",
    (_sentence("It was repaired on Tuesday.", 1), _sentence(UNCITED)),
    check=REJECTED_CHECK,
)


TEACHERS_REPLY = _answer("q", (_sentence("On Tuesday.", 1),), "the repairer")


def test_the_writers_step_is_named_as_the_quality_monitor_names_the_writer():
    assert CITED_ANSWER == AgentType.CITED_ANSWER.value


class TestScoringAReply:
    @pytest.mark.parametrize(
        "reply, recorded, score",
        [
            (_answer("q", (_sentence("On Tuesday.", 1),)), ACCEPTED, 1.0),
            (_answer("q", (_sentence("In May.", 2),), "the rest"), ACCEPTED, 1.0),
            (_answer("q", missing="gate repair date"), ACCEPTED, 0.0),
            (_answer("q", missing="gate height"), UNANSWERED, 1.0),
            (_answer("q", (_sentence("On Tuesday.", 1),)), UNANSWERED, 1.0),
            (
                _answer("q", (_sentence("x"),), check="a sentence cites no item: 'x'"),
                ACCEPTED,
                0.0,
            ),
        ],
    )
    def test_against_an_accepted_answer_a_reply_must_keep_the_answer(
        self, reply, recorded, score
    ):
        assert _written_answer_score(reply, recorded) == score

    @pytest.mark.parametrize(
        "reply, score",
        [
            # Rejected again.
            (_answer("q", (_sentence(UNCITED),), check=REJECTED_CHECK), 0.0),
            # The rejected sentence with a citation attached.
            (_answer("q", (_sentence(UNCITED, 1),)), 0.0),
            # No sentence, the rest named missing.
            (_answer("q", missing="who repaired the gate"), 1.0),
            # A cited sentence of five words, four of them among the eight
            # distinct words of the rejected one: F1 = 2 * 4/5 * 4/8 / (4/5 + 4/8).
            (
                _answer("q", (_sentence("The gate is repaired now", 1),)),
                1.0 - (2 * (4 / 5) * (4 / 8) / ((4 / 5) + (4 / 8))),
            ),
        ],
    )
    def test_against_a_rejected_answer_a_reply_must_not_repeat_the_sentence(
        self, reply, score
    ):
        assert _written_answer_score(reply, REJECTED) == pytest.approx(score, abs=1e-12)

    def test_a_reply_to_an_answer_rejected_for_another_reason_scores_on_the_check(
        self,
    ):
        outside = _answer(
            "q",
            (_sentence("It was repaired.", 9),),
            check="a sentence cites [9] outside the 2 items given: 'It was repaired.'",
        )

        assert _written_answer_score(ACCEPTED, outside) == 1.0
        assert _written_answer_score(outside, outside) == 0.0

    @pytest.mark.parametrize(
        "verdicts, score",
        [
            # Every part the items hold is stated, and no other.
            ([(True, True), (False, False)], 1.0),
            # A part the items hold is left out.
            ([(True, True), (True, False)], 0.0),
            # A part the items do not hold is stated.
            ([(True, True), (False, True)], 0.0),
            # The items hold nothing asked for and nothing is stated.
            ([(False, False)], 1.0),
        ],
    )
    def test_against_an_answer_recorded_with_the_teachers_reply_the_judge_decides(
        self, verdicts, score
    ):
        recorded = RecordedAnswer(
            "q",
            ITEMS,
            (),
            "gate repair date and repairer",
            CITED_ANSWER_CHECK_ACCEPTED,
            teacher=TEACHERS_REPLY,
            parts=(JudgedPart("when", True, False, True),),
        )
        reply = _answer("q", (_sentence("On Tuesday.", 1),), "the repairer")
        judged: list = []

        def judge(written, teacher):
            judged.append((written, teacher))
            return tuple(
                JudgedPart(f"part {n}", held, stated, True)
                for n, (held, stated) in enumerate(verdicts)
            )

        assert _written_answer_score(reply, recorded, judge) == score
        assert judged == [(reply, TEACHERS_REPLY)]

    def test_a_reply_the_citation_check_rejects_is_not_sent_to_the_judge(self):
        recorded = RecordedAnswer(
            "q", ITEMS, (), "all of it", CITED_ANSWER_CHECK_ACCEPTED, TEACHERS_REPLY
        )
        rejected = _answer("q", (_sentence("On Tuesday."),), check=REJECTED_CHECK)
        judged: list = []

        assert _written_answer_score(rejected, recorded, judged.append) == 0.0
        assert judged == []

    def test_an_answer_recorded_with_the_teachers_reply_needs_the_judge(self):
        recorded = RecordedAnswer(
            "when was gate nine repaired",
            ITEMS,
            (),
            "all of it",
            CITED_ANSWER_CHECK_ACCEPTED,
            TEACHERS_REPLY,
        )

        with pytest.raises(ValueError) as raised:
            _written_answer_score(ACCEPTED, recorded)

        assert str(raised.value) == (
            "the reply to 'when was gate nine repaired' can only be scored by the "
            "teacher's judge: the answer was recorded with the teacher's reply"
        )

    def test_a_probe_set_scores_the_mean_over_accepted_and_rejected_probes(self):
        def answer(request):
            asked = request["messages"][-1]["content"]
            if "who repaired the gate" in asked:
                return json.dumps(
                    {"sentences": [{"text": UNCITED, "cites": []}], "missing": ""}
                )
            return json.dumps(
                {"sentences": [{"text": "On Tuesday.", "cites": [1]}], "missing": ""}
            )

        judged_alone = RecordedAnswer(
            "when was gate nine repaired",
            ITEMS,
            (),
            "all of it",
            CITED_ANSWER_CHECK_ACCEPTED,
            TEACHERS_REPLY,
        )
        judged: list = []

        def judge(written, teacher):
            judged.append((written.request, written.sentences, teacher))
            return (JudgedPart("when", True, False, True),)

        def never(written, teacher):
            raise AssertionError("an answer recorded alone is not judged")

        requests: list = []
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            score = _probe_set_score(
                CitedAnswerModule(),
                [
                    AnswerProbe(ACCEPTED, never),
                    AnswerProbe(UNANSWERED, never),
                    AnswerProbe(judged_alone, judge),
                ],
                [AnswerProbe(REJECTED, never)],
                CITED_ANSWER,
            )

        # The accepted and the unanswered probes earn 1.0 each, the judged one
        # and the repeated rejected sentence nothing.
        assert score == pytest.approx(2 / 4)
        assert len(requests) == 4
        assert judged == [
            (
                "when was gate nine repaired",
                (_sentence("On Tuesday.", 1),),
                TEACHERS_REPLY,
            )
        ]

    def test_an_empty_probe_set_is_refused(self):
        with pytest.raises(ValueError) as raised:
            _probe_set_score(CitedAnswerModule(), [], [], CITED_ANSWER)

        assert str(raised.value) == "no probes to score the cited_answer module on"


def _row(answer: RecordedAnswer) -> dict:
    return {
        "query": answer.request,
        "output": json.dumps(
            {
                "results": [],
                "value": {
                    "items": list(answer.items),
                    "sentences": [s.model_dump() for s in answer.sentences],
                    "text": "",
                    "missing": answer.missing,
                    "check": answer.check,
                },
            }
        ),
    }


class TestReadingTheTriggerRows:
    def test_rows_are_read_back_in_order_as_the_answers_recorded(self):
        frame = pd.DataFrame([_row(REJECTED), _row(ACCEPTED), _row(UNANSWERED)])

        assert _recorded_answers(frame) == [REJECTED, ACCEPTED, UNANSWERED]

    def test_a_row_of_another_agent_is_refused(self):
        frame = pd.DataFrame(
            [{"query": "q", "output": json.dumps({"results": [{"video_id": "v1"}]})}]
        )

        with pytest.raises(ValueError) as raised:
            _recorded_answers(frame)

        assert str(raised.value) == "the row for 'q' holds no recorded answer"


def _rejected(request: str) -> RecordedAnswer:
    return _answer(
        request,
        (_sentence("It was repaired on Tuesday.", 1), _sentence(UNCITED)),
        check=REJECTED_CHECK,
    )


def _teacher(lm, built: list):
    def build():
        built.append(lm)
        return lm

    return build


class TestFillingExamplesFromTheTeachersReplies:
    def test_a_reply_that_passes_becomes_an_example_and_one_that_repeats_does_not(
        self,
    ):
        replies = {
            # Rejected by the citation check.
            "who repaired gate one": {
                "sentences": [{"text": UNCITED, "cites": []}],
                "missing": "",
            },
            # The rejected sentence, now cited.
            "who repaired gate two": {
                "sentences": [{"text": UNCITED, "cites": [1]}],
                "missing": "",
            },
            "who repaired gate three": {"sentences": [], "missing": "gate three"},
            "who repaired gate four": {"sentences": [], "missing": "gate four"},
            "who repaired gate five": {"sentences": [], "missing": "gate five"},
        }
        requests: list = []
        built: list = []

        def answer(request):
            asked = request["messages"][-1]["content"].split("\n")[1]
            return json.dumps(replies[asked])

        with recorded_completion_lm(answer, requests) as lm:
            module, picked = _writer_with_examples(
                [ACCEPTED],
                [_rejected(request) for request in replies],
                _teacher(lm, built),
            )

        assert TEACHER_EXAMPLE_MIN_SCORE == 0.5
        assert picked.counts() == {"answered": 1, "partial": 0, "unanswered": 2}
        assert [demo["request"] for demo in module.writer.demos] == [
            "when was the gate repaired",
            "who repaired gate three",
            "who repaired gate four",
        ]
        # Every rejected request was asked once: room for an answered and a
        # partial example was still open after the fifth.
        assert [
            request["messages"][-1]["content"].split("\n")[1] for request in requests
        ] == list(replies)
        # The teacher answers with the stock writer: a system and a user turn.
        assert [len(request["messages"]) for request in requests] == [2] * 5
        assert built == [lm]

    def test_a_reply_recorded_with_the_answer_is_the_example_and_nothing_is_asked(
        self,
    ):
        def short(request: str, teacher: RecordedAnswer, *parts) -> RecordedAnswer:
            return RecordedAnswer(
                request,
                ITEMS,
                (),
                "all of it",
                CITED_ANSWER_CHECK_ACCEPTED,
                teacher=teacher,
                parts=tuple(parts),
            )

        when = JudgedPart("when it was repaired", True, False, True)
        who = JudgedPart("who repaired it", False, False, False)
        rows = [
            short(
                "when was gate six repaired",
                _answer("when was gate six repaired", (_sentence("On Tuesday.", 1),)),
                when,
            ),
            # The teacher's own reply failed the citation check.
            short(
                "when was gate seven repaired",
                _answer(
                    "when was gate seven repaired",
                    (_sentence("On Tuesday."),),
                    check=REJECTED_CHECK,
                ),
                when,
            ),
            short(
                "when and who repaired gate eight",
                _answer(
                    "when and who repaired gate eight",
                    (_sentence("On Tuesday.", 1),),
                    "who repaired gate eight",
                ),
                when,
                who,
            ),
            # The teacher's reply leaves out a part the items hold.
            short(
                "when was gate nine repaired",
                _answer("when was gate nine repaired", missing="gate nine repair"),
                JudgedPart("when it was repaired", True, False, False),
            ),
            # The teacher's reply states a part the items do not hold.
            short(
                "who repaired gate ten",
                _answer("who repaired gate ten", (_sentence("Imran did.", 1),)),
                JudgedPart("who repaired it", False, False, True),
            ),
        ]
        requests: list = []
        built: list = []

        with recorded_completion_lm("unused", requests) as lm:
            module, picked = _writer_with_examples([], rows, _teacher(lm, built))

        assert (requests, built) == ([], [])
        assert picked.counts() == {"answered": 1, "partial": 1, "unanswered": 0}
        assert [
            (demo["request"], demo["sentences"], demo["missing"])
            for demo in module.writer.demos
        ] == [
            (
                "when was gate six repaired",
                [{"text": "On Tuesday.", "cites": [1]}],
                "",
            ),
            (
                "when and who repaired gate eight",
                [{"text": "On Tuesday.", "cites": [1]}],
                "who repaired gate eight",
            ),
        ]

    def test_no_reply_is_asked_for_once_every_shape_is_full(self):
        def sized(request, missing=""):
            return _answer(request, (_sentence("On Tuesday.", 1),), missing)

        accepted = [
            sized("a one"),
            sized("a two"),
            sized("p one", "the rest"),
            sized("p two", "the rest"),
            _answer("u one", missing="gate height"),
            _answer("u two", missing="gate weight"),
        ]
        requests: list = []
        built: list = []
        with recorded_completion_lm("unused", requests) as lm:
            module, picked = _writer_with_examples(
                accepted, [REJECTED], _teacher(lm, built)
            )

        assert (requests, built) == ([], [])
        assert picked.counts() == {"answered": 2, "partial": 2, "unanswered": 2}
        assert [demo["request"] for demo in module.writer.demos] == [
            "a one",
            "p one",
            "u one",
            "a two",
            "p two",
            "u two",
        ]

    def test_a_teacher_that_cannot_be_built_stops_the_step(self):
        def no_teacher():
            raise RuntimeError("LLM teacher endpoint http://t/v1 is unreachable")

        with pytest.raises(RuntimeError) as raised:
            _writer_with_examples([ACCEPTED], [REJECTED], no_teacher)

        assert str(raised.value) == "LLM teacher endpoint http://t/v1 is unreachable"


def _writer(count: int) -> CitedAnswerModule:
    module = CitedAnswerModule()
    module.writer.demos = [
        worked_example(_answer(f"request {n}", missing=f"what {n} needs"))
        for n in range(count)
    ]
    return module


def _prompt_tokens(module: CitedAnswerModule, answer: RecordedAnswer) -> int:
    """What the stub endpoint counts for the request ``module`` sends."""
    return stub_token_count(
        module.dspy_adapter.format(
            module.writer.signature,
            module.writer.demos,
            {"request": answer.request, "items": "\n".join(answer.items)},
        )
    )


class TestCuttingExamplesToTheServedWindow:
    LONG = _answer("the longest request " + "word " * 300, missing="x")

    def _lm(self, stub, max_tokens: int = 100):
        return create_dspy_lm(
            LLMEndpointConfig(
                model="openai/stub-writer",
                api_base=stub.api_base,
                max_tokens=max_tokens,
            )
        )

    def test_the_leading_examples_that_fit_the_longest_request_are_kept(self):
        with_three = _prompt_tokens(_writer(3), self.LONG)
        with_four = _prompt_tokens(_writer(4), self.LONG)
        stub = serve_llm_endpoint(model="stub-writer", context_window=with_three + 100)
        try:
            module = _writer(6)
            kept = _fit_writer_examples(module, self._lm(stub), [ACCEPTED, self.LONG])
        finally:
            stub.close()

        assert with_three < with_four
        assert kept == (3, 6)
        assert [demo["request"] for demo in module.writer.demos] == [
            "request 0",
            "request 1",
            "request 2",
        ]

    def test_every_example_is_kept_when_the_window_holds_them_all(self):
        stub = serve_llm_endpoint(model="stub-writer", context_window=100_000)
        try:
            module = _writer(6)
            kept = _fit_writer_examples(module, self._lm(stub), [self.LONG])
        finally:
            stub.close()

        assert kept == (6, 6)
        assert len(module.writer.demos) == 6

    def test_none_is_kept_when_the_longest_request_fills_the_window(self):
        bare = _prompt_tokens(_writer(0), self.LONG)
        stub = serve_llm_endpoint(model="stub-writer", context_window=bare + 100)
        try:
            module = _writer(6)
            kept = _fit_writer_examples(module, self._lm(stub), [self.LONG])
        finally:
            stub.close()

        assert kept == (0, 6)
        assert module.writer.demos == []

    def test_an_lm_that_knows_no_window_is_refused(self):
        lm = create_dspy_lm(LLMEndpointConfig(model="openai/recorded"))
        with pytest.raises(ContextWindowUnavailableError) as raised:
            _fit_writer_examples(_writer(2), lm, [ACCEPTED])

        assert str(raised.value) == (
            "'openai/recorded' does not know the context window of the endpoint "
            "serving the answer writer, so its examples cannot be sized"
        )

    def test_an_endpoint_that_is_down_cannot_size_the_examples(self):
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model="openai/stub-writer",
                api_base="http://127.0.0.1:9/v1",
                max_tokens=100,
            )
        )

        with pytest.raises(ContextWindowUnavailableError) as raised:
            _fit_writer_examples(_writer(2), lm, [ACCEPTED])

        assert "http://127.0.0.1:9/v1" in str(raised.value)
