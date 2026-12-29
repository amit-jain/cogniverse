"""How relevant found results are to their query, for the agents that write
about them. One rule for all: a relevance is stated only when every result has
one on the same 0 to 1 scale."""

from typing import Any, Dict, List, Optional

from cogniverse_vespa.search_backend import EMBEDDING_CLOSENESS_FEATURE


def comparable_relevances(results: List[Dict[str, Any]]) -> Optional[List[float]]:
    """How close each of ``results`` is to the query, from 0 to 1, in order.

    None when there are none, or when any of them was not measured by the
    closeness of the same embedding model: their ``score``, and similarities
    on other scales, say nothing beside each other."""
    measured = [result.get("similarity") for result in results]
    if not measured or not all(isinstance(each, dict) for each in measured):
        return None
    if {each["measure"] for each in measured} != {EMBEDDING_CLOSENESS_FEATURE}:
        return None
    if len({each["model"] for each in measured}) > 1:
        return None
    return [each["value"] for each in measured]


def relevance_labels(results: List[Dict[str, Any]]) -> List[str]:
    """``relevance: 0.56`` for each of ``results``, or empty for them all when
    they have no relevance on one scale."""
    relevances = comparable_relevances(results)
    if relevances is None:
        return [""] * len(results)
    return [f"relevance: {relevance:.2f}" for relevance in relevances]


def titled_line(title: str, content_type: str, label: str) -> str:
    """``- <title> (<content type>, <relevance label>)``, as the model reads a
    result, without the label when it is empty."""
    return f"- {title} ({', '.join(filter(None, (content_type, label)))})"
