"""A late-interaction second pass over the first hits of a search.

The retrieval order of a search's first hits is fused with their order under
a ColBERT model's MaxSim score against the query. Fusion is reciprocal rank,
so a hit both orders agree on stays put and a hit the model ranks well moves
up, without either score scale entering the result.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

import numpy as np

RRF_K = 60
SECOND_PASS_SOURCES = frozenset({"document", "wiki"})
# Per source, the field of a hit that its ranking orders by before the match.
SECOND_PASS_TIER_FIELDS = {"wiki": "origin"}


def maxsim(query_tokens: np.ndarray, text_tokens: np.ndarray) -> float:
    """Sum over query tokens of each one's best match among the text's tokens."""
    return float((query_tokens @ text_tokens.T).max(axis=1).sum())


async def second_pass_order(
    config: Any,
    source: str,
    query: str,
    texts: Sequence[Optional[str]],
    tiers: Optional[Sequence[Any]] = None,
) -> List[int]:
    """The positions of ``texts`` after the configured second pass for
    ``source``: unchanged when ``config`` turns none on for it. A hit moves
    only among the hits sharing its entry in ``tiers``. The encoder is the
    configured profile's, resolved through its inference service; the encodes
    run off the event loop."""
    import asyncio

    from cogniverse_core.query.encoders import QueryEncoderFactory

    settings = second_pass_settings(config)
    unchanged = list(range(len(texts)))
    if settings is None or source not in settings["sources"]:
        return unchanged
    if not _compared(texts, tiers, settings["max_candidates"]):
        return unchanged
    encoder = await asyncio.to_thread(
        QueryEncoderFactory.create_encoder, settings["profile"], config=config
    )
    return await asyncio.to_thread(
        LateInteractionSecondPass(encoder.model, settings["max_candidates"]).order,
        query,
        list(texts),
        tiers,
    )


def second_pass_depth(config: Any, source: str, requested: int) -> int:
    """How many hits a search of ``source`` retrieves to return ``requested``.

    With the second pass on for the source, ``overfetch`` times the requested
    count, up to ``max_candidates``: the pass can only promote a hit it was
    given. Never fewer than requested."""
    settings = second_pass_settings(config)
    if settings is None or source not in settings["sources"]:
        return requested
    return max(
        requested, min(requested * settings["overfetch"], settings["max_candidates"])
    )


def _tier_places(
    texts: Sequence[Optional[str]], tiers: Optional[Sequence[Any]], top_n: int
) -> List[List[int]]:
    """The places among the first ``top_n`` hits that each tier holds, in
    retrieval order; one tier of them all when ``tiers`` is None."""
    if tiers is not None and len(tiers) != len(texts):
        raise ValueError(
            f"second pass was given {len(texts)} hits and {len(tiers)} tiers"
        )
    places: dict[Any, List[int]] = {}
    for i in range(min(top_n, len(texts))):
        places.setdefault(tiers[i] if tiers is not None else None, []).append(i)
    return list(places.values())


def _compared(
    texts: Sequence[Optional[str]], tiers: Optional[Sequence[Any]], top_n: int
) -> List[int]:
    """Positions the model scores: hits with text whose tier has another."""
    compared = []
    for places in _tier_places(texts, tiers, top_n):
        with_text = [i for i in places if texts[i] and texts[i].strip()]
        if len(with_text) > 1:
            compared.extend(with_text)
    return sorted(compared)


def second_pass_settings(config: Any) -> Optional[dict]:
    """The second pass a deployment configures, or None when it is off.

    Reads ``reranking``: ``enabled`` turns it on, and ``second_pass`` names
    the ``sources`` it applies to, the ``profile`` whose ColBERT encoder
    scores, how many times the requested count a search retrieves
    (``overfetch``) and the most hits the pass scores (``max_candidates``).

    Raises:
        ValueError: ``reranking.enabled`` is true and ``second_pass`` is
            missing or malformed.
    """
    reranking = (config.get("reranking") if config is not None else None) or {}
    if not isinstance(reranking, Mapping) or reranking.get("enabled") is not True:
        return None
    settings = reranking.get("second_pass")
    if not isinstance(settings, Mapping):
        raise ValueError(
            "reranking.enabled is true but reranking.second_pass is not an object"
        )
    sources = settings.get("sources")
    if (
        not isinstance(sources, list)
        or not sources
        or not set(sources) <= SECOND_PASS_SOURCES
    ):
        raise ValueError(
            "reranking.second_pass.sources must list one or more of "
            f"{sorted(SECOND_PASS_SOURCES)}, got {sources!r}"
        )
    profile = settings.get("profile")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError(
            "reranking.second_pass.profile must name the profile whose ColBERT "
            f"encoder scores, got {profile!r}"
        )
    counts = {}
    for key in ("overfetch", "max_candidates"):
        value = settings.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 2:
            raise ValueError(
                f"reranking.second_pass.{key} must be an integer of 2 or more, "
                f"got {value!r}"
            )
        counts[key] = value
    return {"sources": tuple(sources), "profile": profile, **counts}


class LateInteractionSecondPass:
    """Re-orders the first ``top_n`` hits of a search.

    ``model`` is a ColBERT model: ``encode(texts, is_query=...)`` returns one
    per-token matrix per text. Within each tier, the model's order permutes
    the hits that have text among the places they hold, and the fused order
    fills the places the tier holds; a hit with no text keeps its place in
    both orders. Hits past ``top_n`` follow in their retrieval order.
    """

    def __init__(self, model: Any, top_n: int) -> None:
        self._model = model
        self._top_n = top_n

    def order(
        self,
        query: str,
        texts: Sequence[Optional[str]],
        tiers: Optional[Sequence[Any]] = None,
    ) -> List[int]:
        """The positions of ``texts`` in their order after the second pass."""
        ordered = list(range(len(texts)))
        compared = _compared(texts, tiers, self._top_n)
        if not compared:
            return ordered
        query_tokens = np.asarray(
            self._model.encode([query], is_query=True)[0], dtype=np.float32
        )
        matrices = self._model.encode([texts[i] for i in compared], is_query=False)
        if len(matrices) != len(compared):
            raise RuntimeError(
                f"second pass encoded {len(compared)} texts and got "
                f"{len(matrices)} matrices"
            )
        scores = {
            i: maxsim(query_tokens, np.asarray(matrix, dtype=np.float32))
            for i, matrix in zip(compared, matrices)
        }
        for places in _tier_places(texts, tiers, self._top_n):
            rank = {i: n for n, i in enumerate(places)}
            scored = [i for i in places if i in scores]
            model_rank = dict(rank)
            for holder, i in zip(scored, sorted(scored, key=lambda i: (-scores[i], i))):
                model_rank[i] = rank[holder]
            points = {
                i: 1.0 / (RRF_K + rank[i] + 1) + 1.0 / (RRF_K + model_rank[i] + 1)
                for i in places
            }
            fused = sorted(places, key=lambda i: (-points[i], i))
            for place, i in zip(places, fused):
                ordered[place] = i
        return ordered
