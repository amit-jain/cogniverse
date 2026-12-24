"""Retried Vespa ``/search/`` POST shared by the media search agents.

The image / audio / document agents each POSTed directly to Vespa with a bare
``requests.post`` and turned any non-200 into ``return []`` — so a transient
connection reset or a 5xx during an outage read as "no results" with no retry.
This helper retries transient failures and RAISES on a persistent 5xx or
connection error so the outage surfaces instead of masquerading as empty
results. 4xx responses (a malformed query) are returned for the caller to
handle.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

import requests

from cogniverse_core.agents.base import AgentConfigurationError
from cogniverse_core.common.utils.retry import RetryConfig, retry_with_backoff
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_vespa.ranking_strategy_extractor import rank_profile_timeout_s
from cogniverse_vespa.search_timeout import SearchTimedOut, vespa_timed_out

logger = logging.getLogger(__name__)

_SEARCH_RETRY = RetryConfig(max_attempts=3, exceptions=(requests.RequestException,))

# Seconds the HTTP client waits past a query's time budget for Vespa's answer.
HTTP_TIMEOUT_MARGIN_S = 5.0


class VespaSearchDegraded(RuntimeError):
    """A Vespa query returned soft-timeout errors (HTTP 200 + root.errors), or
    searched only part of the documents where the caller needs them all."""


class VespaSearchError(RuntimeError):
    """A Vespa ``/search/`` query returned a persistent non-2xx status.

    ``vespa_search_post`` retries transient failures and raises on a persistent
    5xx; a 4xx (a malformed query — schema/dim drift) comes back for the caller
    to surface. Returning [] instead read a hard query error as "no results".
    """


_LONG_VECTOR = re.compile(r"\[(-?[0-9.eE+-]+(?:,\s*-?[0-9.eE+-]+){15,})\]")


def vespa_error_detail(response) -> str:
    """Vespa's own error text for a failed ``/search/`` response, with each
    long vector it echoes back shortened so the reason after it survives."""

    def shorten(match: re.Match) -> str:
        return f"[{match.group(1).count(',') + 1} values]"

    try:
        errors = response.json()["root"]["errors"]
        text = "; ".join(
            f"{e.get('summary', '')}: {e.get('message', '')}" for e in errors
        )
    except (ValueError, KeyError, TypeError):
        text = response.text
    return _LONG_VECTOR.sub(shorten, text)[:1000]


def vespa_search_children(
    data: dict, correlation_id: str = "", *, whole: bool = False
) -> list:
    """Return ``root.children``, raising when the query was degraded.

    A Vespa soft-timeout arrives as HTTP 200 + ``root.errors`` (code 12) +
    partial/empty ``children``. Iterating those as if complete silently
    returns degraded results. Mirror ``search_backend._process_results``:
    raise on errors, warn on degraded coverage, else return the hits.

    ``whole`` raises on degraded coverage too. A caller that deletes, or
    writes, what follows from a document not being listed needs it: the
    documents Vespa did not search are missing from the hits and the total.
    """
    root = (data or {}).get("root", {}) or {}
    errors = root.get("errors")
    tag = f" [{correlation_id}]" if correlation_id else ""
    if errors:
        raise VespaSearchDegraded(f"Vespa query returned errors{tag}: {errors}")
    coverage = root.get("coverage", {})
    if not isinstance(coverage, dict):
        # A non-object coverage shape must not crash result parsing.
        coverage = {}
    if coverage.get("degraded"):
        if whole:
            raise VespaSearchDegraded(
                f"Vespa searched only part of the documents{tag}: {coverage}"
            )
        logger.warning("Vespa coverage degraded: %s", coverage.get("degraded"))
    return root.get("children", []) or []


def vespa_hit_fields(hit: dict, required: tuple) -> dict:
    """The summary fields of one hit, carrying every ``required`` name.

    A document removed between match and summary fill can come back as a hit
    without ``fields`` and with no ``root.errors``; a hit missing a field every
    matched document carries is a degraded answer, not a document.
    """
    fields = hit.get("fields")
    missing = [
        name for name in required if not isinstance(fields, dict) or name not in fields
    ]
    if missing:
        raise VespaSearchDegraded(
            f"Vespa returned hit {hit.get('id')} without summary fields {missing}"
        )
    return fields


def ranking_timeout_s(schema_loader: Any, schema_name: str, ranking: str) -> float:
    """The time budget, in seconds, that the schema folder of an agent's
    ``schema_loader`` declares for rank profile ``ranking`` of ``schema_name``.

    Raises:
        AgentConfigurationError: ``schema_loader`` is not a
            ``FilesystemSchemaLoader``.
        RankProfileNotDeclaredError: The folder declares no such schema, or
            the schema no such rank profile.
    """
    if not isinstance(schema_loader, FilesystemSchemaLoader):
        raise AgentConfigurationError(
            f"The time budget of ranking '{ranking}' of schema '{schema_name}' is "
            "read from the schema folder of a FilesystemSchemaLoader; the agent's "
            f"schema_loader is a {type(schema_loader).__name__}"
        )
    return rank_profile_timeout_s(schema_loader.base_path, schema_name, ranking)


@retry_with_backoff(config=_SEARCH_RETRY)
def vespa_search_post(
    endpoint: str, params: dict, *, timeout_s: float, correlation_id: str = ""
) -> requests.Response:
    """POST ``params`` to ``{endpoint}/search/`` on a time budget of
    ``timeout_s`` seconds, retrying transient failures.

    The budget is sent as Vespa's ``timeout``; the HTTP client waits
    ``HTTP_TIMEOUT_MARGIN_S`` longer for the answer.

    Raises:
        ValueError: ``params`` carries its own ``timeout``.
        SearchTimedOut: Vespa answered that the query ran out of its time
            budget; not retried.
        requests.HTTPError: Vespa answered 5xx on every attempt.
    """
    if "timeout" in params:
        raise ValueError(
            f"Query parameters carry timeout={params['timeout']!r}; the query's "
            "time budget is the timeout_s argument"
        )
    budget_s = float(timeout_s)
    resp = requests.post(
        f"{endpoint.rstrip('/')}/search/",
        json={**params, "timeout": f"{budget_s}s"},
        timeout=budget_s + HTTP_TIMEOUT_MARGIN_S,
    )
    if resp.status_code in (200, 504):
        try:
            body = resp.json()
        except ValueError:
            body = None
        root = (body.get("root") if isinstance(body, dict) else None) or {}
        if vespa_timed_out(root.get("errors"), root.get("coverage")):
            raise SearchTimedOut(
                schema=params["model.restrict"],
                ranking=params.get("ranking.profile", params.get("ranking", "default")),
                timeout_s=budget_s,
                correlation_id=correlation_id,
            )
    if resp.status_code >= 500:
        # Server/backend error — raise so the retry wrapper backs off and, if it
        # persists, propagates instead of being flattened to no-results.
        raise requests.HTTPError(
            f"Vespa search returned {resp.status_code}: {resp.text[:200]}"
        )
    return resp


# Query tensors each rank profile of a MaxSim schema (image_colpali_mv,
# document_text, document_visual) reads.
MAXSIM_RANKING_INPUTS: Dict[str, tuple] = {
    "default": ("qtb",),
    "bm25_only": (),
    "float_float": ("qt",),
    "binary_binary": ("qtb",),
    "float_binary": ("qt",),
    "phased": ("qtb", "qt"),
    "hybrid_float_bm25": ("qt",),
    "hybrid_binary_bm25": ("qtb",),
}


def maxsim_profile_ranking(
    profile_name: str, config: Any, requested: Optional[str] = None
) -> str:
    """The rank profile an agent's own MaxSim query of ``profile_name`` ranks
    with: ``requested``, else the profile's ``default_ranking``.

    ``config`` holds ``backend.profiles``. Raises ``ValueError`` when the
    profile is not configured and ``RankingUnavailableError`` when the ranking
    is not one of ``MAXSIM_RANKING_INPUTS``.
    """
    from cogniverse_foundation.config.utils import rank_profile_for

    profiles = {}
    if config is not None:
        profiles = (config.get("backend") or {}).get("profiles") or {}
    if profile_name not in profiles:
        raise ValueError(
            f"Profile '{profile_name}' is not configured; its ranking cannot be "
            f"resolved. Configured profiles: {sorted(profiles)}"
        )
    return rank_profile_for(
        profile_name, profiles[profile_name], MAXSIM_RANKING_INPUTS, requested
    )


def ranking_scores_text(ranking: str) -> bool:
    """Whether ``ranking`` scores the query's words (a bm25 term)."""
    return "bm25" in ranking


def maxsim_query_inputs(ranking: str, query_embedding: Any) -> Dict[str, Any]:
    """The ``input.query(...)`` parameters ``ranking`` reads, built from a
    float query embedding: ``qt`` as given, ``qtb`` sign-binarized and packed.
    A 2-D embedding becomes a mapped ``{token: vector}`` tensor."""
    import numpy as np

    def cells(tensor: Any) -> Any:
        if tensor.ndim == 2:
            return {str(i): row.tolist() for i, row in enumerate(tensor)}
        return tensor.tolist()

    params: Dict[str, Any] = {}
    for name in MAXSIM_RANKING_INPUTS[ranking]:
        if name == "qt":
            params["input.query(qt)"] = cells(query_embedding)
        else:
            binary = np.packbits(
                np.where(query_embedding > 0, 1, 0).astype(np.uint8), axis=-1
            ).astype(np.int8)
            params["input.query(qtb)"] = cells(binary)
    return params
