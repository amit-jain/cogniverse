"""Which Vespa answers mean "this query ran out of its time budget".

The three HTTP 504 timeout answers are verbatim from Vespa 8.668.5 (cluster
probe 2026-11-24, budgets 1 ms, 3 ms and 5 ms), as is the HTTP 200 answer
whose ranking outran its budget (SOFT_TIMEOUT_ANSWER); the others mutate one
property of them away.
"""

from __future__ import annotations

import copy

import pytest

from cogniverse_vespa.search_timeout import (
    SearchTimedOut,
    query_timeout_s,
    vespa_timed_out,
)
from tests.utils.vespa_test_helpers import NON_IDEAL_STATE_ANSWER, SOFT_TIMEOUT_ANSWER

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

NO_TIME_LEFT = {
    "root": {
        "id": "toplevel",
        "relevance": 1.0,
        "fields": {"totalCount": 0},
        "errors": [
            {
                "code": 12,
                "summary": "Timed out",
                "message": "No time left after waiting for 1ms to execute query",
            }
        ],
    }
}
BEFORE_SENDING = {
    "root": {
        "id": "toplevel",
        "relevance": 1.0,
        "fields": {"totalCount": 0},
        "coverage": {
            "coverage": 100,
            "documents": 0,
            "full": True,
            "nodes": 0,
            "results": 1,
            "resultsFull": 1,
        },
        "errors": [
            {
                "code": 12,
                "summary": "Timed out",
                "source": "cogniverse_content",
                "message": "Timeout before sending request to cogniverse_content",
            }
        ],
    }
}
SUMMARY_INCOMPLETE = {
    "root": {
        "id": "toplevel",
        "relevance": 1.0,
        "fields": {"totalCount": 888},
        "coverage": {
            "coverage": 89,
            "documents": 888,
            "degraded": {
                "match-phase": False,
                "timeout": True,
                "adaptive-timeout": False,
                "non-ideal-state": False,
            },
            "full": False,
            "nodes": 1,
            "results": 1,
            "resultsFull": 0,
        },
        "errors": [
            {
                "code": 12,
                "summary": "Timed out",
                "message": (
                    "Summary data is incomplete: Timed out waiting for summary "
                    "data. 1 responses outstanding."
                ),
            }
        ],
    }
}


def _timed_out(answer: dict) -> bool:
    root = answer["root"]
    return vespa_timed_out(root.get("errors"), root.get("coverage"))


@pytest.mark.parametrize(
    "answer",
    [NO_TIME_LEFT, BEFORE_SENDING, SUMMARY_INCOMPLETE],
    ids=["no_time_left", "before_sending", "summary_incomplete"],
)
def test_vespas_timeout_answers_are_timeouts(answer):
    assert _timed_out(answer) is True
    assert vespa_timed_out(answer["root"]["errors"]) is True


def test_a_partial_answer_whose_ranking_ran_out_of_time_is_a_timeout():
    assert SOFT_TIMEOUT_ANSWER["root"].get("errors") is None
    assert _timed_out(SOFT_TIMEOUT_ANSWER) is True


def test_a_partial_answer_from_a_node_outside_its_ideal_state_is_not_a_timeout():
    assert _timed_out(NON_IDEAL_STATE_ANSWER) is False
    answer = copy.deepcopy(SOFT_TIMEOUT_ANSWER)
    answer["root"]["coverage"]["degraded"]["non-ideal-state"] = True
    assert _timed_out(answer) is False


def test_a_partial_answer_degraded_by_nothing_is_not_a_timeout():
    answer = copy.deepcopy(SOFT_TIMEOUT_ANSWER)
    answer["root"]["coverage"]["degraded"]["timeout"] = False
    assert _timed_out(answer) is False


def test_a_partial_answer_cut_by_match_phase_limits_is_not_a_timeout():
    answer = copy.deepcopy(SOFT_TIMEOUT_ANSWER)
    answer["root"]["coverage"]["degraded"]["match-phase"] = True
    assert _timed_out(answer) is False


def test_a_timeout_on_a_node_outside_its_ideal_state_is_an_endpoint_fault():
    answer = copy.deepcopy(SUMMARY_INCOMPLETE)
    answer["root"]["coverage"]["degraded"]["non-ideal-state"] = True
    assert _timed_out(answer) is False


def test_a_timeout_beside_another_error_is_not_only_a_timeout():
    answer = copy.deepcopy(NO_TIME_LEFT)
    answer["root"]["errors"].append(
        {"code": 10, "summary": "Backend communication error", "message": "x"}
    )
    assert _timed_out(answer) is False


@pytest.mark.parametrize(
    "errors", [None, [], "Timed out", [{"summary": "Timed out"}], [12]]
)
def test_errors_that_are_not_a_list_of_code_12_entries_are_not_a_timeout(errors):
    assert vespa_timed_out(errors) is False


@pytest.mark.parametrize(
    ("value", "seconds"),
    [(None, None), ("2.0s", 2.0), ("500ms", 0.5), ("1ms", 0.001), (2, 2.0), ("3", 3.0)],
)
def test_query_timeout_reads_vespas_duration_forms(value, seconds):
    assert query_timeout_s(value) == seconds


def test_a_timeout_that_is_no_duration_is_refused():
    with pytest.raises(
        ValueError, match=r"Vespa query timeout 'soon' is not a duration"
    ):
        query_timeout_s("soon")


@pytest.mark.parametrize(
    ("timeout_s", "budget"),
    [
        (2.0, "its 2 s budget"),
        (0.001, "its 0.001 s budget"),
        (None, "Vespa's default time budget"),
    ],
)
def test_a_timed_out_search_names_schema_ranking_and_budget(timeout_s, budget):
    exc = SearchTimedOut(
        schema="image_embeddinggemma2_sv",
        ranking="float_binary",
        timeout_s=timeout_s,
        correlation_id="c-1",
    )
    assert str(exc) == (
        f"[c-1] Query on image_embeddinggemma2_sv ranked by 'float_binary' "
        f"ran out of {budget}"
    )
