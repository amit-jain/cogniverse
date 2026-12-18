"""Whether a trained adapter replaces what serves today, from paired per-query
correctness on one holdout, and where a router adapter's decisions are right
often enough to act on."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Literal, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PromotionDecision:
    decision: Literal["promote", "keep", "reject"]
    candidate_accuracy: float
    base_accuracy: float
    active_accuracy: Optional[float]
    wins: int
    losses: int
    p_value: float


def decide_promotion(
    candidate: Sequence[bool],
    base: Sequence[bool],
    active: Optional[Sequence[bool]],
    alpha: float = 0.05,
) -> PromotionDecision:
    """``promote`` when the candidate is more accurate than the base and the
    active adapter and beats the more accurate of them with one-sided exact
    McNemar p < ``alpha``; ``reject`` when it is less accurate than the base;
    otherwise ``keep``. ``wins``/``losses``/``p_value`` are against that
    reference: the active adapter when it is at least as accurate as the
    base, else the base."""
    lengths = [len(candidate), len(base)] + (
        [len(active)] if active is not None else []
    )
    if len(set(lengths)) != 1:
        raise ValueError(
            "candidate, base and active must score the same queries: lengths "
            + ", ".join(str(n) for n in lengths)
        )
    if lengths[0] == 0:
        raise ValueError("no holdout queries to compare candidate and base on")
    candidate_accuracy = _accuracy(candidate)
    base_accuracy = _accuracy(base)
    active_accuracy = _accuracy(active) if active is not None else None

    reference = base
    if active is not None and active_accuracy >= base_accuracy:
        reference = active
    wins = sum(1 for c, r in zip(candidate, reference) if c and not r)
    losses = sum(1 for c, r in zip(candidate, reference) if r and not c)
    p_value = _one_sided_sign_p(wins, losses)

    best = max(base_accuracy, active_accuracy if active_accuracy is not None else 0.0)
    if candidate_accuracy > best and p_value < alpha:
        decision = "promote"
    elif candidate_accuracy < base_accuracy:
        decision = "reject"
    else:
        decision = "keep"
    return PromotionDecision(
        decision=decision,
        candidate_accuracy=candidate_accuracy,
        base_accuracy=base_accuracy,
        active_accuracy=active_accuracy,
        wins=wins,
        losses=losses,
        p_value=p_value,
    )


def _accuracy(results: Sequence[bool]) -> float:
    return sum(1 for r in results if r) / len(results)


def _one_sided_sign_p(wins: int, losses: int) -> float:
    """Chance of at least ``wins`` wins among the discordant pairs if the
    candidate were no better than the reference."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


@dataclass(frozen=True)
class RouterThresholds:
    """Where a router adapter's answers are right often enough on its holdout.

    A top probability at or above ``bind`` binds the index; below it, a second
    probability at or above ``top2_floor`` searches the top two. ``None``
    when no set of holdout queries reaches the target. ``bound``/``top2`` are
    the holdout queries each threshold admits, ``*_right`` those it got right
    (the right label first, or among the top two).
    """

    bind: Optional[float]
    top2_floor: Optional[float]
    holdout: int
    bound: int
    bound_right: int
    top2: int
    top2_right: int


def _lowest_qualifying(
    rows: Sequence[Tuple[float, bool]], target: float
) -> Tuple[Optional[float], int, int]:
    """The lowest score whose rows at or above it are at least ``target``
    right, with how many rows that admits and how many of them are right.
    ``rows`` are ``(score, right)`` sorted by score, highest first; rows tied
    at one score enter together."""
    best: Tuple[Optional[float], int, int] = (None, 0, 0)
    right = 0
    for index, (score, is_right) in enumerate(rows):
        right += is_right
        seen = index + 1
        if (seen == len(rows) or rows[index + 1][0] < score) and right / seen >= target:
            best = (score, seen, right)
    return best


def router_thresholds(
    predictions: Sequence[Mapping[str, float]],
    labels: Sequence[str],
    target: float = 0.95,
) -> RouterThresholds:
    """Thresholds from a router adapter's holdout ``predictions`` (each
    label's probability) and the holdout's right ``labels``."""
    if not predictions:
        raise ValueError("router thresholds need a non-empty holdout")
    if len(predictions) != len(labels):
        raise ValueError(
            f"{len(predictions)} predictions for {len(labels)} holdout labels"
        )
    ranked = [
        sorted(prediction.items(), key=lambda item: -item[1])
        for prediction in predictions
    ]
    tops = sorted(
        ((order[0][1], order[0][0] == label) for order, label in zip(ranked, labels)),
        key=lambda row: -row[0],
    )
    bind, bound, bound_right = _lowest_qualifying(tops, target)
    seconds = sorted(
        (
            (order[1][1], label in (order[0][0], order[1][0]))
            for order, label in zip(ranked, labels)
            if bind is None or order[0][1] < bind
        ),
        key=lambda row: -row[0],
    )
    top2_floor, top2, top2_right = _lowest_qualifying(seconds, target)
    return RouterThresholds(
        bind=bind,
        top2_floor=top2_floor,
        holdout=len(predictions),
        bound=bound,
        bound_right=bound_right,
        top2=top2,
        top2_right=top2_right,
    )
