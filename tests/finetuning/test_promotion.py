"""Promote an adapter only when it beats both the base and the active adapter."""

import pytest

from cogniverse_finetuning.evaluation.promotion import (
    PromotionDecision,
    RouterGate,
    RouterThresholds,
    check_router_gate,
    decide_promotion,
    router_thresholds,
)

pytestmark = pytest.mark.unit


def _pairs(both_right: int, wins: int, losses: int, both_wrong: int):
    """Paired per-query correctness: (candidate, reference)."""
    candidate = (
        [True] * both_right + [True] * wins + [False] * losses + [False] * both_wrong
    )
    reference = (
        [True] * both_right + [False] * wins + [True] * losses + [False] * both_wrong
    )
    return candidate, reference


def test_a_significant_win_over_the_base_promotes():
    candidate, base = _pairs(both_right=20, wins=12, losses=2, both_wrong=6)

    assert decide_promotion(candidate, base, None) == PromotionDecision(
        decision="promote",
        candidate_accuracy=0.8,
        base_accuracy=0.55,
        active_accuracy=None,
        wins=12,
        losses=2,
        p_value=pytest.approx(0.0064697265625),
    )


def test_beating_the_base_but_not_the_active_adapter_keeps():
    candidate, base = _pairs(both_right=20, wins=12, losses=2, both_wrong=6)
    active = [True] * 34 + [False] * 6

    decision = decide_promotion(candidate, base, active)

    assert (
        decision.decision,
        decision.active_accuracy,
        decision.wins,
        decision.losses,
    ) == (
        "keep",
        0.85,
        0,
        2,
    )


def test_a_significant_loss_to_the_base_rejects():
    candidate, base = _pairs(both_right=20, wins=2, losses=12, both_wrong=6)

    decision = decide_promotion(candidate, base, None)

    assert (decision.decision, decision.wins, decision.losses) == ("reject", 2, 12)
    assert decision.p_value == pytest.approx(0.99908447265625)


def test_a_small_win_keeps():
    candidate, base = _pairs(both_right=10, wins=3, losses=1, both_wrong=6)

    decision = decide_promotion(candidate, base, None)

    assert (decision.decision, decision.p_value) == ("keep", 0.3125)


def test_unequal_lengths_raise():
    with pytest.raises(ValueError) as raised:
        decide_promotion([True, False], [True], None)

    assert str(raised.value) == (
        "candidate, base and active must score the same queries: lengths 2, 1"
    )


def test_an_empty_holdout_raises():
    with pytest.raises(ValueError) as raised:
        decide_promotion([], [], [])

    assert str(raised.value) == "no holdout queries to compare candidate and base on"


def test_failing_the_gate_keeps_a_candidate_the_holdout_would_promote():
    candidate, base = _pairs(both_right=20, wins=12, losses=2, both_wrong=6)

    held = decide_promotion(candidate, base, None, gate_passed=False)
    passed = decide_promotion(candidate, base, None, gate_passed=True)

    assert (held.decision, held.gate_passed, held.wins, held.losses) == (
        "keep",
        False,
        12,
        2,
    )
    assert (passed.decision, passed.gate_passed) == ("promote", True)


def test_failing_the_gate_leaves_a_rejected_candidate_rejected():
    candidate, base = _pairs(both_right=20, wins=2, losses=12, both_wrong=6)

    decision = decide_promotion(candidate, base, None, gate_passed=False)

    assert (decision.decision, decision.gate_passed) == ("reject", False)


def test_without_a_gate_the_decision_records_none():
    candidate, base = _pairs(both_right=20, wins=12, losses=2, both_wrong=6)

    assert decide_promotion(candidate, base, None).gate_passed is None


def _gate_rows(**per_source):
    """Gate sources and paired correctness from ``source=(both_right, wins,
    losses, both_wrong)``: (sources, candidate, reference)."""
    sources, candidate, reference = [], [], []
    for source, counts in per_source.items():
        c, r = _pairs(*counts)
        sources += [source] * len(c)
        candidate += c
        reference += r
    return sources, candidate, reference


def test_losing_three_questions_of_one_source_fails_the_gate_even_when_the_total_holds():
    sources, candidate, active = _gate_rows(image=(17, 0, 3, 0), video=(17, 3, 0, 0))

    assert check_router_gate(sources, candidate, active, "active") == RouterGate(
        passed=False,
        reference="active",
        by_source={
            "image": {"questions": 20, "active": 20, "candidate": 17},
            "video": {"questions": 20, "active": 17, "candidate": 20},
        },
    )


def test_losing_two_questions_of_a_source_passes_when_the_total_holds():
    sources, candidate, active = _gate_rows(
        audio=(18, 0, 2, 0), wiki=(10, 2, 0, 8), code=(20, 0, 0, 0)
    )

    assert check_router_gate(sources, candidate, active, "active") == RouterGate(
        passed=True,
        reference="active",
        by_source={
            "audio": {"questions": 20, "active": 20, "candidate": 18},
            "wiki": {"questions": 20, "active": 10, "candidate": 12},
            "code": {"questions": 20, "active": 20, "candidate": 20},
        },
    )


def test_fewer_right_in_total_fails_the_gate_with_no_source_losing_more_than_two():
    sources, candidate, base = _gate_rows(
        image=(19, 0, 1, 0), audio=(19, 0, 1, 0), document=(5, 0, 1, 14)
    )

    gate = check_router_gate(sources, candidate, base, "base")

    assert (gate.passed, gate.reference, gate.by_source["document"]) == (
        False,
        "base",
        {"questions": 20, "base": 6, "candidate": 5},
    )


@pytest.mark.parametrize(
    "sources, candidate, reference, message",
    [
        ([], [], [], "no gate questions to compare the candidate on"),
        (
            ["video", "image"],
            [True, False],
            [True],
            "gate sources, candidate and reference must score the same "
            "questions: lengths 2, 2, 1",
        ),
    ],
    ids=["empty", "unpaired"],
)
def test_an_unusable_gate_is_refused(sources, candidate, reference, message):
    with pytest.raises(ValueError) as caught:
        check_router_gate(sources, candidate, reference, "active")

    assert str(caught.value) == message


LABELS = ("video", "image", "audio", "document")


def _prediction(first: str, top: float, second: str, runner_up: float) -> dict:
    """Probabilities over the four router labels, ``first`` then ``second``,
    the rest sharing what is left."""
    rest = [label for label in LABELS if label not in (first, second)]
    share = round((1 - top - runner_up) / 2, 6)
    return {first: top, second: runner_up, rest[0]: share, rest[1]: share}


def test_the_bind_threshold_is_the_lowest_top_probability_still_95_percent_right():
    """Twenty queries, tops 0.99 down to 0.80; the one at 0.81 is wrong.
    From the top, 19 seen with 18 right is 0.947, but all 20 with 19 right is
    0.95, so the lowest qualifying top is 0.80 and every query is bound."""
    tops = [round(0.99 - 0.01 * i, 2) for i in range(20)]
    predictions = [_prediction("video", top, "image", 0.01) for top in tops]
    truth = ["image" if top == 0.81 else "video" for top in tops]

    assert router_thresholds(predictions, truth) == RouterThresholds(
        bind=0.80,
        top2_floor=None,
        holdout=20,
        bound=20,
        bound_right=19,
        top2=0,
        top2_right=0,
    )


def test_queries_tied_at_one_top_probability_enter_together():
    """Eighteen right at 0.95, then three tied at 0.90 of which one is right.
    The first of the tie alone would make 19 of 19, but the tie enters whole:
    19 of 21 is 0.905, so the threshold stays at 0.95 with 18 bound."""
    predictions = [_prediction("video", 0.95, "image", 0.03)] * 18 + [
        _prediction("video", 0.90, "image", 0.05)
    ] * 3
    truth = ["video"] * 19 + ["audio"] * 2

    assert router_thresholds(predictions, truth) == RouterThresholds(
        bind=0.95,
        top2_floor=None,
        holdout=21,
        bound=18,
        bound_right=18,
        top2=0,
        top2_right=0,
    )


def test_below_the_bind_threshold_the_top_two_floor_covers_the_right_label():
    """Ten confident and right queries bind at 0.90. Of the ten unsure ones
    (top 0.50), the right label is the second in all four whose second is at
    least 0.40, and in neither the first nor the second for one of the six
    below it: the floor is 0.40."""
    confident = [_prediction("video", 0.90, "image", 0.05)] * 10
    unsure_high = [_prediction("image", 0.50, "video", 0.40)] * 4
    unsure_low = [_prediction("image", 0.50, "video", 0.20)] * 6
    truth = ["video"] * 10 + ["video"] * 4 + ["image"] * 5 + ["audio"]

    assert router_thresholds(
        confident + unsure_high + unsure_low, truth
    ) == RouterThresholds(
        bind=0.90,
        top2_floor=0.40,
        holdout=20,
        bound=10,
        bound_right=10,
        top2=4,
        top2_right=4,
    )


def test_a_holdout_where_no_decision_is_right_often_enough_binds_nothing():
    predictions = [_prediction("video", 0.90, "image", 0.05)] * 4
    truth = ["audio", "video", "audio", "video"]

    assert router_thresholds(predictions, truth) == RouterThresholds(
        bind=None,
        top2_floor=None,
        holdout=4,
        bound=0,
        bound_right=0,
        top2=0,
        top2_right=0,
    )


@pytest.mark.parametrize(
    "predictions, truth, message",
    [
        ([], [], "router thresholds need a non-empty holdout"),
        (
            [{"video": 1.0}],
            ["video", "image"],
            "1 predictions for 2 holdout labels",
        ),
    ],
    ids=["empty", "unpaired"],
)
def test_an_unusable_holdout_is_refused(predictions, truth, message):
    with pytest.raises(ValueError) as caught:
        router_thresholds(predictions, truth)

    assert str(caught.value) == message


STEPS_QUESTIONS = ["one"] * 20 + ["several"] * 20


def _steps_right(one: int, several: int) -> list[bool]:
    return (
        [True] * one
        + [False] * (20 - one)
        + [True] * several
        + [False] * (20 - several)
    )


def test_the_steps_gate_passes_at_nineteen_plain_searches_and_eighteen_analyses():
    from cogniverse_finetuning.evaluation.promotion import (
        STEPS_GATE_MIN_RIGHT,
        LabelGate,
        check_label_gate,
    )

    assert STEPS_GATE_MIN_RIGHT == {"one": 0.95, "several": 0.9}
    assert check_label_gate(
        STEPS_QUESTIONS, _steps_right(19, 18), STEPS_GATE_MIN_RIGHT
    ) == LabelGate(
        passed=True,
        by_label={
            "one": {"questions": 20, "candidate": 19, "needed": 19},
            "several": {"questions": 20, "candidate": 18, "needed": 18},
        },
    )


@pytest.mark.parametrize(
    "one, several", [(18, 20), (20, 17), (0, 20), (20, 0)], ids=str
)
def test_the_steps_gate_fails_below_either_labels_minimum(one, several):
    from cogniverse_finetuning.evaluation.promotion import (
        STEPS_GATE_MIN_RIGHT,
        check_label_gate,
    )

    gate = check_label_gate(
        STEPS_QUESTIONS, _steps_right(one, several), STEPS_GATE_MIN_RIGHT
    )

    assert (gate.passed, gate.by_label) == (
        False,
        {
            "one": {"questions": 20, "candidate": one, "needed": 19},
            "several": {"questions": 20, "candidate": several, "needed": 18},
        },
    )


def test_the_steps_gate_needs_a_whole_number_of_questions_right():
    from cogniverse_finetuning.evaluation.promotion import (
        STEPS_GATE_MIN_RIGHT,
        check_label_gate,
    )

    gate = check_label_gate(
        ["one"] * 7 + ["several"] * 3,
        [True] * 7 + [True, True, False],
        STEPS_GATE_MIN_RIGHT,
    )

    assert (gate.passed, gate.by_label) == (
        False,
        {
            "one": {"questions": 7, "candidate": 7, "needed": 7},
            "several": {"questions": 3, "candidate": 2, "needed": 3},
        },
    )


@pytest.mark.parametrize(
    "labels, candidate, message",
    [
        ([], [], "no gate questions to check the candidate on"),
        (
            ["one", "several"],
            [True],
            "gate labels and candidate must score the same questions: lengths 2, 1",
        ),
        (
            ["one", "many"],
            [True, True],
            "gate labels ['many'] have no minimum in {'one': 0.95, 'several': 0.9}",
        ),
        (
            ["one", "one"],
            [True, True],
            "no gate questions are labelled ['several']",
        ),
    ],
    ids=["empty", "unpaired", "unknown-label", "label-without-questions"],
)
def test_an_unusable_steps_gate_is_refused(labels, candidate, message):
    from cogniverse_finetuning.evaluation.promotion import (
        STEPS_GATE_MIN_RIGHT,
        check_label_gate,
    )

    with pytest.raises(ValueError) as caught:
        check_label_gate(labels, candidate, STEPS_GATE_MIN_RIGHT)

    assert str(caught.value) == message


def test_the_wants_gate_passes_at_twenty_seven_questions_and_twenty_nine_items():
    from cogniverse_finetuning.evaluation.promotion import (
        WANTS_GATE_MIN_RIGHT,
        LabelGate,
        check_label_gate,
    )

    labels = ["answer"] * 30 + ["items"] * 30

    def right(answer, items):
        return (
            [True] * answer
            + [False] * (30 - answer)
            + [True] * items
            + [False] * (30 - items)
        )

    assert WANTS_GATE_MIN_RIGHT == {"answer": 0.9, "items": 0.95}
    assert check_label_gate(labels, right(27, 29), WANTS_GATE_MIN_RIGHT) == LabelGate(
        passed=True,
        by_label={
            "answer": {"questions": 30, "candidate": 27, "needed": 27},
            "items": {"questions": 30, "candidate": 29, "needed": 29},
        },
    )
    assert [
        check_label_gate(labels, right(answer, items), WANTS_GATE_MIN_RIGHT).passed
        for answer, items in [(26, 30), (30, 28)]
    ] == [False, False]
