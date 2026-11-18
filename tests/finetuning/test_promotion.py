"""Promote an adapter only when it beats both the base and the active adapter."""

import pytest

from cogniverse_finetuning.evaluation.promotion import (
    PromotionDecision,
    decide_promotion,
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
