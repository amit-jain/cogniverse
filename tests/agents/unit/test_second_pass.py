"""The second pass puts a search's first hits in a ColBERT model's order. The
model here is exact arithmetic: every text and query is one unit token, so a
text's MaxSim score is its dot product with the query and the expected orders
can be written out."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from cogniverse_agents.search.second_pass import (
    LateInteractionSecondPass,
    maxsim,
    second_pass_settings,
)
from tests.fixtures.shipped_config import load_shipped_config

REPO_ROOT = Path(__file__).resolve().parents[3]

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

# text -> its score against QUERY
SCORES = {
    "alpha": 0.1,
    "bravo": 0.2,
    "charlie": 0.9,
    "delta": 0.6,
    "echo": 0.3,
    "foxtrot": 0.6,
}
QUERY = "which one"


class _ScoringModel:
    """One token per text whose first component is the text's score."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self._lock = threading.Lock()

    def encode(self, texts, is_query=False):
        with self._lock:
            self.calls.append((tuple(texts), is_query))
        if is_query:
            return [[[1.0, 0.0]] for _ in texts]
        return [[[SCORES[text], 0.0]] for text in texts]


def test_maxsim_sums_each_query_tokens_best_match():
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    text = np.array([[0.5, 0.1], [0.2, 0.9], [0.4, 0.4]])

    assert maxsim(query, text) == pytest.approx(0.5 + 0.9)


def test_the_hits_take_the_models_order_whatever_their_retrieval_order():
    """Retrieval alpha, bravo, charlie, delta; the model scores charlie 0.9,
    delta 0.6, bravo 0.2, alpha 0.1. The hit retrieved first is the model's
    last and ends last."""
    model = _ScoringModel()
    texts = ["alpha", "bravo", "charlie", "delta"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts)

    assert [texts[i] for i in order] == ["charlie", "delta", "bravo", "alpha"]
    assert model.calls == [((QUERY,), True), (tuple(texts), False)]


def test_hits_the_model_scores_equally_keep_their_retrieval_order():
    model = _ScoringModel()

    assert [
        LateInteractionSecondPass(model, top_n=10).order(QUERY, texts)
        for texts in (
            ["alpha", "foxtrot", "delta", "charlie"],
            ["alpha", "delta", "foxtrot", "charlie"],
        )
    ] == [[3, 1, 2, 0], [3, 1, 2, 0]]


def test_hits_past_top_n_follow_in_retrieval_order_unscored():
    model = _ScoringModel()
    texts = ["alpha", "bravo", "charlie", "delta", "echo"]

    order = LateInteractionSecondPass(model, top_n=3).order(QUERY, texts)

    # delta scores above bravo and alpha and is past the first three.
    assert [texts[i] for i in order] == ["charlie", "bravo", "alpha", "delta", "echo"]
    assert model.calls[1] == (("alpha", "bravo", "charlie"), False)


def test_a_hit_without_text_keeps_its_place():
    """The second hit has no text (a page image): the model orders the others
    charlie, delta, alpha among places 1, 3 and 4."""
    model = _ScoringModel()
    texts = ["alpha", None, "charlie", "delta"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts)

    assert order == [2, 1, 3, 0]
    assert model.calls[1] == (("alpha", "charlie", "delta"), False)


def test_a_hit_is_reordered_only_among_the_hits_of_its_own_tier():
    """Retrieval ranks the saved tier above the filed one. charlie, the
    model's best, is filed: it moves up its tier and stays below every saved
    hit. Without tiers it is first."""
    model = _ScoringModel()
    texts = ["alpha", "delta", "bravo", "echo", "charlie"]
    tiers = ["saved", "saved", "filed", "filed", "filed"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts, tiers)
    untiered = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts)

    assert [texts[i] for i in order] == ["delta", "alpha", "charlie", "echo", "bravo"]
    assert [texts[i] for i in untiered] == [
        "charlie",
        "delta",
        "echo",
        "bravo",
        "alpha",
    ]
    assert model.calls[1] == (tuple(texts), False)


def test_tiers_interleaved_in_retrieval_each_keep_their_own_places():
    """Hits of one tier permute among the places that tier holds, wherever
    those places are."""
    model = _ScoringModel()
    texts = ["alpha", "charlie", "bravo", "delta", "echo"]
    tiers = ["a", "b", "a", "b", "a"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts, tiers)

    # Tier a holds places 1, 3, 5 with alpha, bravo, echo; the model ranks
    # echo, bravo, alpha. Tier b holds places 2, 4 with charlie, delta, as the
    # model ranks them.
    assert [texts[i] for i in order] == ["echo", "charlie", "bravo", "delta", "alpha"]


def test_a_tier_with_one_text_is_not_sent_to_the_model():
    model = _ScoringModel()
    texts = ["alpha", "bravo", "charlie", None]
    tiers = ["saved", "saved", "filed", "filed"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts, tiers)

    assert order == [1, 0, 2, 3]
    assert model.calls == [((QUERY,), True), (("alpha", "bravo"), False)]


def test_tiers_of_single_texts_call_no_model():
    model = _ScoringModel()

    order = LateInteractionSecondPass(model, top_n=10).order(
        QUERY, ["alpha", "bravo", "charlie"], ["saved", "filed", "index"]
    )

    assert order == [0, 1, 2]
    assert model.calls == []


def test_tiers_that_do_not_cover_every_hit_are_refused():
    with pytest.raises(ValueError) as refused:
        LateInteractionSecondPass(_ScoringModel(), top_n=10).order(
            QUERY, ["alpha", "bravo"], ["saved"]
        )

    assert str(refused.value) == "second pass was given 2 hits and 1 tiers"


@pytest.mark.parametrize(
    "texts",
    [[], ["alpha"], [None, None, None], ["alpha", "", "   "], [None, "bravo"]],
)
def test_fewer_than_two_texts_to_compare_leaves_the_order_and_calls_no_model(texts):
    model = _ScoringModel()

    assert LateInteractionSecondPass(model, top_n=10).order(QUERY, texts) == list(
        range(len(texts))
    )
    assert model.calls == []


def test_a_model_failure_reaches_the_caller():
    class _Down:
        def encode(self, texts, is_query=False):
            raise ConnectionError("colbert_pylate refused")

    with pytest.raises(ConnectionError) as failure:
        LateInteractionSecondPass(_Down(), top_n=10).order(QUERY, ["alpha", "bravo"])

    assert str(failure.value) == "colbert_pylate refused"


def test_a_short_answer_from_the_model_is_refused():
    class _Short(_ScoringModel):
        def encode(self, texts, is_query=False):
            return super().encode(texts, is_query)[:1]

    with pytest.raises(RuntimeError) as failure:
        LateInteractionSecondPass(_Short(), top_n=10).order(QUERY, ["alpha", "bravo"])

    assert str(failure.value) == "second pass encoded 2 texts and got 1 matrices"


def test_orders_computed_together_match_the_orders_computed_alone():
    model = _ScoringModel()
    second_pass = LateInteractionSecondPass(model, top_n=10)
    lists = [
        ["alpha", "bravo", "charlie", "delta"],
        ["delta", "charlie", "bravo", "alpha"],
        ["echo", None, "alpha", "charlie"],
    ] * 4
    alone = [second_pass.order(QUERY, texts) for texts in lists]
    together = threading.Barrier(len(lists))

    def order(texts):
        together.wait(10)
        return second_pass.order(QUERY, texts)

    with ThreadPoolExecutor(len(lists)) as pool:
        assert list(pool.map(order, lists)) == alone


SETTINGS = {
    "sources": ["document", "wiki"],
    "profile": "document_text_semantic",
    "overfetch": 10,
    "max_candidates": 100,
}


def test_settings_are_read_only_when_reranking_is_enabled():
    assert [
        second_pass_settings(config)
        for config in (
            {},
            {"reranking": {"enabled": False, "second_pass": SETTINGS}},
            {"reranking": {"enabled": True, "second_pass": SETTINGS}},
        )
    ] == [
        None,
        None,
        {
            "sources": ("document", "wiki"),
            "profile": "document_text_semantic",
            "overfetch": 10,
            "max_candidates": 100,
        },
    ]


@pytest.mark.parametrize(
    ("second_pass", "message"),
    [
        (None, "reranking.enabled is true but reranking.second_pass is not an object"),
        (
            {**SETTINGS, "sources": ["video"]},
            "reranking.second_pass.sources must list one or more of "
            "['document', 'wiki'], got ['video']",
        ),
        (
            {**SETTINGS, "sources": []},
            "reranking.second_pass.sources must list one or more of "
            "['document', 'wiki'], got []",
        ),
        (
            {**SETTINGS, "profile": ""},
            "reranking.second_pass.profile must name the profile whose ColBERT "
            "encoder scores, got ''",
        ),
        (
            {**SETTINGS, "overfetch": 1},
            "reranking.second_pass.overfetch must be an integer of 2 or more, got 1",
        ),
        (
            {**SETTINGS, "overfetch": True},
            "reranking.second_pass.overfetch must be an integer of 2 or more, got True",
        ),
        (
            {key: value for key, value in SETTINGS.items() if key != "max_candidates"},
            "reranking.second_pass.max_candidates must be an integer of 2 or "
            "more, got None",
        ),
    ],
)
def test_malformed_settings_are_refused_naming_the_key(second_pass, message):
    with pytest.raises(ValueError) as refused:
        second_pass_settings(
            {"reranking": {"enabled": True, "second_pass": second_pass}}
        )

    assert str(refused.value) == message


@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [[], [None, None], ["alpha", None], ["alpha"]])
async def test_hits_with_nothing_to_compare_resolve_no_encoder(texts):
    """A page-only tenant's hits carry no text: the configured profile's
    encoder is not resolved, so its service being absent fails nothing."""
    from cogniverse_agents.search.second_pass import second_pass_order

    config = {
        "reranking": {"enabled": True, "second_pass": SETTINGS},
        "backend": {"profiles": {}},
    }

    assert await second_pass_order(config, "document", QUERY, texts) == list(
        range(len(texts))
    )


def test_a_search_retrieves_ten_times_what_it_returns_up_to_the_ceiling():
    """The pass can only promote a hit it was given: a search retrieves
    ``overfetch`` times the requested count, no more than ``max_candidates``
    and never fewer than requested, and is cut back after the pass."""
    from cogniverse_agents.search.second_pass import second_pass_depth

    on = {"reranking": {"enabled": True, "second_pass": SETTINGS}}
    off = {"reranking": {"enabled": False, "second_pass": SETTINGS}}

    assert [
        second_pass_depth(config, source, requested)
        for config, source, requested in (
            (on, "wiki", 3),
            (on, "document", 1),
            (on, "document", 10),
            (on, "document", 25),
            (on, "document", 150),
            (on, "video", 3),
            (off, "wiki", 3),
            (None, "wiki", 3),
        )
    ] == [30, 10, 100, 100, 150, 3, 3, 3]


def test_a_hit_retrieved_below_the_requested_count_is_promoted_into_it():
    """Three hits are asked for and the best text is retrieved fourth. Seen by
    the pass it is first, and the third hit, which the model ranks last, is
    out of the three."""
    model = _ScoringModel()
    texts = ["delta", "echo", "alpha", "charlie", "bravo"]

    order = LateInteractionSecondPass(model, top_n=10).order(QUERY, texts)

    assert [texts[i] for i in order][:3] == ["charlie", "delta", "echo"]
    assert [texts[i] for i in range(3)] == ["delta", "echo", "alpha"]


def test_the_shipped_second_pass_is_off_and_ready_to_turn_on():
    config = load_shipped_config(REPO_ROOT / "configs" / "config.json")

    assert second_pass_settings(config) is None
    config["reranking"]["enabled"] = True
    assert second_pass_settings(config) == {
        "sources": ("document",),
        "profile": "document_text_semantic",
        "overfetch": 10,
        "max_candidates": 100,
    }
