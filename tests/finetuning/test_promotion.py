"""Promote an adapter only when it beats both the base and the active adapter."""

import pytest

from cogniverse_finetuning.evaluation.promotion import (
    PromotionDecision,
    RouterThresholds,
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
