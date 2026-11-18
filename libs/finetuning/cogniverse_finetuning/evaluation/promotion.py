"""Whether a trained adapter replaces what serves today, from paired per-query
correctness on one holdout."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Literal, Optional, Sequence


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
