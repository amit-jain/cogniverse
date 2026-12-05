"""Whether a trained adapter replaces what serves today, from paired per-query
correctness on one holdout and, for a router adapter, on its gate questions,
and where a source adapter's decisions are right often enough to act on."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, comb
from typing import Dict, Literal, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PromotionDecision:
    decision: Literal["promote", "keep", "reject"]
    candidate_accuracy: float
    base_accuracy: float
    active_accuracy: Optional[float]
    wins: int
    losses: int
    p_value: float
    gate_passed: Optional[bool] = None


def decide_promotion(
    candidate: Sequence[bool],
    base: Sequence[bool],
    active: Optional[Sequence[bool]],
    alpha: float = 0.05,
    gate_passed: Optional[bool] = None,
) -> PromotionDecision:
    """``promote`` when the candidate is more accurate than the base and the
    active adapter, beats the more accurate of them with one-sided exact
    McNemar p < ``alpha`` and did not fail the gate (``gate_passed`` False);
    ``reject`` when it is less accurate than the base; otherwise ``keep``.
    ``wins``/``losses``/``p_value`` are against that reference: the active
    adapter when it is at least as accurate as the base, else the base."""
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
    if candidate_accuracy > best and p_value < alpha and gate_passed is not False:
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
        gate_passed=gate_passed,
    )


@dataclass(frozen=True)
class RouterGate:
    """A candidate router against ``reference`` (the active adapter, or the
    base model when none is active) on the gate questions. ``by_source``
    holds, per source in question order, its questions and how many each got
    right."""

    passed: bool
    reference: Literal["active", "base"]
    by_source: Dict[str, Dict[str, int]]


def check_router_gate(
    sources: Sequence[str],
    candidate: Sequence[bool],
    reference: Sequence[bool],
    reference_name: Literal["active", "base"],
    max_source_loss: int = 2,
) -> RouterGate:
    """``passed`` when the candidate gets at least as many gate questions
    right as the reference and no source more than ``max_source_loss``
    fewer. ``sources`` is each question's right source; ``candidate`` and
    ``reference`` whether each got it right."""
    lengths = [len(sources), len(candidate), len(reference)]
    if len(set(lengths)) != 1:
        raise ValueError(
            "gate sources, candidate and reference must score the same "
            "questions: lengths " + ", ".join(str(n) for n in lengths)
        )
    if not sources:
        raise ValueError("no gate questions to compare the candidate on")
    by_source: Dict[str, Dict[str, int]] = {}
    for source, c, r in zip(sources, candidate, reference):
        counts = by_source.setdefault(
            source, {"questions": 0, reference_name: 0, "candidate": 0}
        )
        counts["questions"] += 1
        counts[reference_name] += r
        counts["candidate"] += c
    passed = sum(candidate) >= sum(reference) and all(
        counts[reference_name] - counts["candidate"] <= max_source_loss
        for counts in by_source.values()
    )
    return RouterGate(passed=passed, reference=reference_name, by_source=by_source)


# The share of each label's gate questions a steps adapter must get right: a
# plain search sent to the orchestrator costs minutes, a missed analysis
# request an incomplete answer.
STEPS_GATE_MIN_RIGHT: Mapping[str, float] = {"one": 0.95, "several": 0.9}
# The same for a wants adapter: an item search judged a question waits on a
# written answer, a missed question gets a list of results in place of one.
WANTS_GATE_MIN_RIGHT: Mapping[str, float] = {"answer": 0.9, "items": 0.95}


@dataclass(frozen=True)
class LabelGate:
    """A candidate steps or wants adapter on its gate questions. ``by_label``
    holds, per label in question order, its questions, how many the
    candidate got right and how many it needed."""

    passed: bool
    by_label: Dict[str, Dict[str, int]]


def check_label_gate(
    labels: Sequence[str], candidate: Sequence[bool], min_right: Mapping[str, float]
) -> LabelGate:
    """``passed`` when the candidate gets at least ``min_right`` of each
    label's gate questions right. ``labels`` is each question's right label;
    ``candidate`` whether the candidate got it. Every label with a minimum
    needs a question."""
    if len(labels) != len(candidate):
        raise ValueError(
            "gate labels and candidate must score the same questions: lengths "
            f"{len(labels)}, {len(candidate)}"
        )
    if not labels:
        raise ValueError("no gate questions to check the candidate on")
    unknown = sorted(set(labels) - set(min_right))
    if unknown:
        raise ValueError(f"gate labels {unknown} have no minimum in {dict(min_right)}")
    absent = sorted(set(min_right) - set(labels))
    if absent:
        raise ValueError(f"no gate questions are labelled {absent}")
    by_label: Dict[str, Dict[str, int]] = {}
    for label, right in zip(labels, candidate):
        counts = by_label.setdefault(label, {"questions": 0, "candidate": 0})
        counts["questions"] += 1
        counts["candidate"] += right
    for label, counts in by_label.items():
        counts["needed"] = ceil(min_right[label] * counts["questions"] - 1e-9)
    return LabelGate(
        passed=all(c["candidate"] >= c["needed"] for c in by_label.values()),
        by_label=by_label,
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
    """Where a router adapter's answers are right often enough on the queries
    it is calibrated on: the gate questions when a run has them, else its
    holdout. ``holdout`` counts those queries.

    A top probability at or above ``bind`` binds the index and it is searched
    alone; below it the two top-ranked indexes are searched, named ``top2``
    when the second probability reaches ``top2_floor``. ``None`` when no set
    of the queries reaches the target. ``bound``/``top2`` are the queries
    each threshold admits, ``*_right`` those it got right (the right label
    first, or among the top two).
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
