"""Training examples for the index router: which collection a search query
belongs to, with where each example came from and how it is phrased."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional, Sequence

import pandas as pd

from cogniverse_agents.gateway_agent import SIMPLE_ROUTE_MAP
from cogniverse_agents.routing.annotation_storage import review_annotation_name
from cogniverse_core.common.router_vocabulary import (
    QUERY_STYLES,
    QueryStyle,
    query_style,
)
from cogniverse_finetuning.dataset.preference_extractor import (
    classify_preference_annotation,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider
from cogniverse_foundation.telemetry.span_contract import read_span_id, read_span_io

RouterSource = Literal["real", "annotated", "generated", "open"]
ROUTING_AGENT_TYPE = "routing"

# The agent a simple raw-results route sends each index to; "text" routes to
# the video search agent too, so the video entry is the one kept.
INDEX_OF_AGENT = {
    agent: modality
    for (modality, generation), agent in SIMPLE_ROUTE_MAP.items()
    if generation == "raw_results" and modality != "text"
}


@dataclass(frozen=True)
class RouterExample:
    query: str
    label: str
    source: RouterSource
    group: str
    style: QueryStyle
    origin: str


async def routed_examples(
    provider: TelemetryProvider,
    project: str,
    labels: Sequence[str],
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
) -> list[RouterExample]:
    """Reviewed routing decisions as examples, in span order.

    A decision becomes an example only through its review
    (``routing_annotation``). A review naming a ``suggested_agent`` labels it
    with that agent's index; an approved one without a suggestion, with the
    index of the agent it routed to. Unreviewed and undecided decisions,
    rejected ones without a suggestion, and labels outside ``labels`` give
    none. Store failures propagate.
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
        label = _reviewed_index(review, read_span_io(span)["output"])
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


def _reviewed_index(review: pd.Series, decision: dict) -> Optional[str]:
    verdict = classify_preference_annotation(review, ROUTING_AGENT_TYPE)
    if verdict is None:
        return None
    metadata = review.get("metadata")
    suggested = metadata.get("suggested_agent") if isinstance(metadata, dict) else None
    if suggested:
        if suggested not in INDEX_OF_AGENT:
            raise ValueError(
                f"routing review on span {review['span_id']} suggests "
                f"{suggested!r}, not one of {sorted(INDEX_OF_AGENT)}"
            )
        return INDEX_OF_AGENT[suggested]
    if verdict != "approved":
        return None
    return INDEX_OF_AGENT.get(decision["chosen_agent"])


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
