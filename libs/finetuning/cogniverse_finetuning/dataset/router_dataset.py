"""Training examples for the index router: which collection a search query
belongs to, with where each example came from and how it is phrased; and the
gate questions a shared router adapter is checked on before it serves."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence, get_args

import pandas as pd

from cogniverse_agents.routing.annotation_storage import review_annotation_name
from cogniverse_core.common.router_vocabulary import (
    FIXED_DECISION,
    QUERY_STYLES,
    ROUTER_SOURCES,
    QueryStyle,
    RouterSteps,
    RouterWants,
    query_style,
)
from cogniverse_finetuning.dataset.preference_extractor import (
    classify_preference_annotation,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider
from cogniverse_foundation.telemetry.span_contract import read_span_id, read_span_io

ExampleOrigin = Literal["real", "annotated", "generated", "open"]
ROUTING_AGENT_TYPE = "routing"
ROUTER_GATE_QUESTIONS = Path(__file__).with_name("router_gate_questions.json")
STEPS_GATE_QUESTIONS = Path(__file__).with_name("router_steps_gate_questions.json")
WANTS_GATE_QUESTIONS = Path(__file__).with_name("router_wants_gate_questions.json")


@dataclass(frozen=True)
class RouterExample:
    query: str
    label: str
    source: ExampleOrigin
    group: str
    style: QueryStyle
    origin: str


async def routed_examples(
    provider: TelemetryProvider,
    project: str,
    labels: Sequence[str],
    source_of_agent: Mapping[str, str],
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
) -> list[RouterExample]:
    """Reviewed routing decisions as examples, in span order.

    A decision becomes an example only through its review
    (``routing_annotation``). A review naming a ``suggested_agent`` labels it
    with that agent's index; an approved one without a suggestion, with the
    index of the agent it routed to. ``source_of_agent`` gives the index each
    searching agent serves (``retrieval_agent_sources``). Unreviewed and undecided decisions,
    rejected ones without a suggestion, and labels outside ``labels`` give
    none; so does a decision whose source the request fixed, the query not
    being what chose it. Store failures propagate.
    """
    spans = await provider.traces.get_all_spans(
        project=project,
        start_time=start_time,
        end_time=end_time,
        filters={"name": SPAN_NAME_ROUTING},
    )
    if spans.empty:
        return []
    annotations = await provider.annotations.get_annotations(
        spans_df=spans,
        project=project,
        annotation_names=[review_annotation_name(ROUTING_AGENT_TYPE)],
    )
    if annotations.empty:
        return []
    if "span_id" not in annotations.columns:
        annotations = annotations.reset_index()
    latest = _latest_per_span(annotations)

    examples = []
    for _, span in spans.sort_values("start_time").iterrows():
        span_id = read_span_id(span)
        review = latest.get(span_id)
        if review is None:
            continue
        decision = read_span_io(span)["output"]
        if decision.get("router_decision") == FIXED_DECISION:
            continue
        label = _reviewed_index(review, decision, source_of_agent)
        if label is None or label not in labels:
            continue
        query = read_span_io(span)["input"]
        examples.append(
            RouterExample(
                query=query,
                label=label,
                source="annotated",
                group=f"span:{span_id}",
                style=query_style(query),
                origin=span_id,
            )
        )
    return examples


def _latest_per_span(annotations: pd.DataFrame) -> dict[str, pd.Series]:
    if "updated_at" in annotations.columns:
        annotations = annotations.sort_values("updated_at")
    return {str(row["span_id"]): row for _, row in annotations.iterrows()}


def _reviewed_index(
    review: pd.Series, decision: dict, source_of_agent: Mapping[str, str]
) -> Optional[str]:
    verdict = classify_preference_annotation(review, ROUTING_AGENT_TYPE)
    if verdict is None:
        return None
    metadata = review.get("metadata")
    suggested = metadata.get("suggested_agent") if isinstance(metadata, dict) else None
    if suggested:
        if suggested not in source_of_agent:
            raise ValueError(
                f"routing review on span {review['span_id']} suggests "
                f"{suggested!r}, not one of {sorted(source_of_agent)}"
            )
        return source_of_agent[suggested]
    if verdict != "approved":
        return None
    return source_of_agent.get(decision["chosen_agent"])


def group_split(
    examples: Sequence[RouterExample], holdout_fraction: float, seed: int
) -> tuple[list[RouterExample], list[RouterExample]]:
    """Hold out whole groups, per label, until each label's holdout reaches
    ``holdout_fraction`` of its examples. A label with one group stays in
    training. The split depends only on the groups and the seed."""
    groups_by_label: dict[str, dict[str, list[RouterExample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for example in examples:
        groups_by_label[example.label][example.group].append(example)

    rng = random.Random(seed)
    held: set[str] = set()
    for label in sorted(groups_by_label):
        groups = groups_by_label[label]
        if len(groups) < 2:
            continue
        order = sorted(groups)
        rng.shuffle(order)
        total = sum(len(rows) for rows in groups.values())
        taken = 0
        for group in order[:-1]:
            if taken >= holdout_fraction * total:
                break
            held.add(group)
            taken += len(groups[group])

    train = [e for e in examples if e.group not in held]
    holdout = [e for e in examples if e.group in held]
    return train, holdout


def router_training_split(
    reviewed: Sequence[RouterExample],
    generated: Sequence[RouterExample],
    opened: Sequence[RouterExample],
    holdout_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[list[RouterExample], list[RouterExample], list[RouterExample]]:
    """Train, validation and holdout examples. The holdout, then the
    validation set from what remains, are group splits of the reviewed
    examples (of the generated ones when there are none, else of the open
    ones); generated examples beside reviewed ones only train."""
    source = list(reviewed or generated or opened)
    rest, holdout = group_split(source, holdout_fraction, seed)
    train, validation = group_split(rest, validation_fraction, seed)
    if reviewed:
        train += list(generated)
    return train, validation, holdout


def style_mix(examples: Sequence[RouterExample]) -> dict[str, dict[QueryStyle, int]]:
    """Per label, how many examples of each phrasing style."""
    mix: dict[str, dict[QueryStyle, int]] = {}
    for example in examples:
        counts = mix.setdefault(example.label, dict.fromkeys(QUERY_STYLES, 0))
        counts[example.style] += 1
    return dict(sorted(mix.items()))


@dataclass(frozen=True)
class GateQuestion:
    query: str
    source: str


@dataclass(frozen=True)
class StepsGateQuestion:
    query: str
    steps: str


@dataclass(frozen=True)
class WantsGateQuestion:
    query: str
    wants: str


def _gate_rows(path: Path, name: str, key: str, allowed: Sequence[str]) -> list[dict]:
    """The questions of the gate file at ``path``, in file order:
    ``{"questions": [{<key>: ..., "query": ...}, ...]}``. Raises ValueError
    naming the file when it cannot be read, holds no questions, or a question
    has other keys, a ``key`` value outside ``allowed``, no text, or the text
    of an earlier one (ignoring case and spacing)."""
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"{name} {path} could not be read") from error
    if not isinstance(document, dict) or not isinstance(
        document.get("questions"), list
    ):
        raise ValueError(f'{name} {path} is not {{"questions": [...]}}')
    rows = document["questions"]
    if not rows:
        raise ValueError(f"{name} {path} has no questions")
    seen: dict[str, int] = {}
    for position, row in enumerate(rows):
        where = f"{name} {path} question {position}"
        keys = sorted(row) if isinstance(row, dict) else None
        if keys != sorted(["query", key]):
            raise ValueError(f"{where} has keys {keys}, not {sorted(['query', key])}")
        if row[key] not in allowed:
            raise ValueError(
                f"{where} has {key} {row[key]!r}, not one of {list(allowed)}"
            )
        query = row["query"]
        text = " ".join(query.split()).casefold() if isinstance(query, str) else ""
        if not text:
            raise ValueError(f"{where} has no query text")
        if text in seen:
            raise ValueError(f"{where} repeats question {seen[text]}")
        seen[text] = position
    return rows


def read_router_gate(path: Optional[Path] = None) -> list[GateQuestion]:
    """The source gate questions at ``path`` (the shipped set when None), in
    file order, each with its right source; see ``_gate_rows``."""
    rows = _gate_rows(
        path or ROUTER_GATE_QUESTIONS, "router gate questions", "source", ROUTER_SOURCES
    )
    return [GateQuestion(query=row["query"], source=row["source"]) for row in rows]


def read_steps_gate(path: Optional[Path] = None) -> list[StepsGateQuestion]:
    """The steps gate questions at ``path`` (the shipped set when None), in
    file order, each ``one`` search or ``several`` steps; see
    ``_gate_rows``."""
    rows = _gate_rows(
        path or STEPS_GATE_QUESTIONS,
        "steps gate questions",
        "steps",
        get_args(RouterSteps),
    )
    return [StepsGateQuestion(query=row["query"], steps=row["steps"]) for row in rows]


def read_wants_gate(path: Optional[Path] = None) -> list[WantsGateQuestion]:
    """The wants gate questions at ``path`` (the shipped set when None), in
    file order, each a request for an ``answer`` or for ``items``; see
    ``_gate_rows``."""
    rows = _gate_rows(
        path or WANTS_GATE_QUESTIONS,
        "wants gate questions",
        "wants",
        get_args(RouterWants),
    )
    return [WantsGateQuestion(query=row["query"], wants=row["wants"]) for row in rows]
