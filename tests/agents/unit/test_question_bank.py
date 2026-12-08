"""The question bank's row contract and the slice each day sends."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from cogniverse_agents.optimizer.question_bank import (
    canonicalize_question_bank_rows,
    questions_for_day,
    serialize_question_bank_rows,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _rows(count):
    return [{"question": f"q{index}", "set": "pages"} for index in range(count)]


class TestCanonicalize:
    def test_rows_are_trimmed_and_keep_their_other_keys_in_order(self):
        rows = [
            {
                "question": "  What does a compiler do? ",
                "set": " pages ",
                "expected": ["vidore_12"],
                "reference_answer": "It translates source code.",
            },
            {"question": "Who lifts the barbell?", "set": "videos"},
        ]

        canonical = canonicalize_question_bank_rows(rows)

        assert canonical == [
            {
                "question": "What does a compiler do?",
                "set": "pages",
                "expected": ["vidore_12"],
                "reference_answer": "It translates source code.",
            },
            {"question": "Who lifts the barbell?", "set": "videos"},
        ]
        assert serialize_question_bank_rows(canonical) == (
            '[{"question":"What does a compiler do?","set":"pages",'
            '"expected":["vidore_12"],"reference_answer":"It translates source code."},'
            '{"question":"Who lifts the barbell?","set":"videos"}]'
        )
        assert rows[0]["question"] == "  What does a compiler do? "

    @pytest.mark.parametrize(
        "rows,message",
        [
            ([], "question_bank must be a non-empty JSON array of rows"),
            ({"question": "q"}, "question_bank must be a non-empty JSON array of rows"),
            (["q"], "question_bank row 1 must be an object"),
            (
                [{"question": "q", "set": "s"}, {"set": "s"}],
                "question_bank row 2 needs a non-empty 'question' string, got None",
            ),
            (
                [{"question": "q", "set": "   "}],
                "question_bank row 1 needs a non-empty 'set' string, got '   '",
            ),
            (
                [{"question": "q", "set": 3}],
                "question_bank row 1 needs a non-empty 'set' string, got 3",
            ),
            (
                [
                    {"question": "Where is the pier?", "set": "a"},
                    {"question": "x", "set": "a"},
                    {"question": " WHERE is the pier? ", "set": "b"},
                ],
                "question_bank row 3 repeats the question of row 1: "
                "'WHERE is the pier?'",
            ),
        ],
        ids=[
            "empty",
            "object",
            "string-row",
            "no-question",
            "blank-set",
            "number-set",
            "repeat",
        ],
    )
    def test_an_unusable_bank_is_refused_naming_the_row(self, rows, message):
        with pytest.raises(ValueError) as caught:
            canonicalize_question_bank_rows(rows)

        assert str(caught.value) == message


class TestQuestionsForDay:
    def test_consecutive_days_take_consecutive_slices_and_wrap(self):
        rows = _rows(10)
        day = date(2026, 12, 8)
        start = (day.toordinal() * 4) % 10

        slices = [
            [row["question"] for row in questions_for_day(rows, day + timedelta(n), 4)]
            for n in range(3)
        ]

        expected = [f"q{(start + i) % 10}" for i in range(12)]
        assert slices == [expected[0:4], expected[4:8], expected[8:12]]

    def test_every_row_is_sent_before_any_row_is_sent_again(self):
        rows = _rows(23)
        sent = []
        for n in range(6):
            sent += [
                row["question"]
                for row in questions_for_day(rows, date(2027, 1, 1) + timedelta(n), 4)
            ]

        assert sorted(sent[:23], key=lambda q: int(q[1:])) == [
            row["question"] for row in rows
        ]
        assert sent[23] == sent[0]

    def test_the_same_day_sends_the_same_rows(self):
        rows = _rows(50)
        day = date(2026, 12, 9)

        assert questions_for_day(rows, day, 7) == questions_for_day(rows, day, 7)

    def test_a_count_above_the_bank_sends_each_row_once(self):
        rows = _rows(3)

        assert sorted(
            row["question"] for row in questions_for_day(rows, date(2026, 12, 8), 40)
        ) == ["q0", "q1", "q2"]

    @pytest.mark.parametrize(
        "rows,count,message",
        [
            (_rows(3), 0, "count must be at least 1, got 0"),
            ([], 4, "an empty question bank has no questions for any day"),
        ],
    )
    def test_no_count_or_no_rows_is_refused(self, rows, count, message):
        with pytest.raises(ValueError) as caught:
            questions_for_day(rows, date(2026, 12, 8), count)

        assert str(caught.value) == message
