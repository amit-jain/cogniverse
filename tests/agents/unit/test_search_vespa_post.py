"""vespa_search_post retries transient failures and surfaces persistent ones.

The media search agents used to POST to Vespa with a bare requests.post and
turn any non-200 into an empty result — so a connection reset or 5xx during an
outage read as "no results" with no retry. This helper retries and raises on a
persistent 5xx / connection error so the outage is visible.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from cogniverse_agents.search.vespa_query import vespa_search_post

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _resp(status, text="ok"):
    return SimpleNamespace(status_code=status, text=text, json=lambda: {})


def test_200_returns_response():
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(200)
    ) as post:
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"})
    assert resp.status_code == 200
    assert post.call_count == 1
    # endpoint trailing slash is normalized to a single /search/
    assert post.call_args.args[0] == "http://vespa:8080/search/"


def test_4xx_returned_without_retry():
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(400)
    ) as post:
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"})
    assert resp.status_code == 400
    assert post.call_count == 1  # client error is not retried


def test_5xx_retries_then_raises():
    with (
        patch("cogniverse_core.common.utils.retry.time.sleep", lambda *_: None),
        patch(
            "cogniverse_agents.search.vespa_query.requests.post",
            return_value=_resp(503, "unavailable"),
        ) as post,
    ):
        with pytest.raises(requests.HTTPError):
            vespa_search_post("http://vespa:8080", {"yql": "x"})
    assert post.call_count == 3  # retried, not flattened to empty


def test_connection_error_retries_then_raises():
    with (
        patch("cogniverse_core.common.utils.retry.time.sleep", lambda *_: None),
        patch(
            "cogniverse_agents.search.vespa_query.requests.post",
            side_effect=requests.ConnectionError("reset"),
        ) as post,
    ):
        with pytest.raises(requests.ConnectionError):
            vespa_search_post("http://vespa:8080", {"yql": "x"})
    assert post.call_count == 3


def test_recovers_after_transient_5xx():
    responses = [_resp(503), _resp(200)]
    with (
        patch("cogniverse_core.common.utils.retry.time.sleep", lambda *_: None),
        patch(
            "cogniverse_agents.search.vespa_query.requests.post",
            side_effect=responses,
        ),
    ):
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"})
    assert resp.status_code == 200


class TestMaxSimRanking:
    """The ranking and query tensors of the agents' own MaxSim queries."""

    CONFIG = {
        "backend": {
            "profiles": {
                "pages": {"default_ranking": "phased"},
                "bare": {},
                "odd": {"default_ranking": "acoustic_similarity"},
            }
        }
    }

    def test_the_table_matches_every_shipped_maxsim_schema(self):
        import json
        from pathlib import Path

        from cogniverse_agents.search.vespa_query import MAXSIM_RANKING_INPUTS

        schemas = Path(__file__).parents[3] / "configs" / "schemas"
        shipped = {}
        for name in ("image_colpali_mv", "document_text", "document_visual"):
            schema = json.loads((schemas / f"{name}_schema.json").read_text())
            shipped[name] = {
                rank_profile["name"]: tuple(
                    entry["name"][len("query(") : -1]
                    for entry in rank_profile.get("inputs", [])
                )
                for rank_profile in schema["rank_profiles"]
            }

        assert shipped == {
            "image_colpali_mv": MAXSIM_RANKING_INPUTS,
            "document_text": MAXSIM_RANKING_INPUTS,
            "document_visual": MAXSIM_RANKING_INPUTS,
        }

    def test_no_request_takes_the_profile_default(self):
        from cogniverse_agents.search.vespa_query import maxsim_profile_ranking

        assert maxsim_profile_ranking("pages", self.CONFIG) == "phased"

    def test_a_request_wins(self):
        from cogniverse_agents.search.vespa_query import maxsim_profile_ranking

        assert maxsim_profile_ranking("pages", self.CONFIG, "bm25_only") == "bm25_only"

    def test_a_profile_without_a_default_is_refused(self):
        from cogniverse_agents.search.vespa_query import maxsim_profile_ranking
        from cogniverse_foundation.config.utils import RankingUnavailableError

        with pytest.raises(RankingUnavailableError) as caught:
            maxsim_profile_ranking("bare", self.CONFIG)

        assert str(caught.value) == (
            "Profile 'bare' declares no default_ranking; name a strategy. "
            "Available strategies: ['default', 'bm25_only', 'float_float', "
            "'binary_binary', 'float_binary', 'phased', 'hybrid_float_bm25', "
            "'hybrid_binary_bm25']"
        )

    def test_a_default_the_query_cannot_feed_is_refused(self):
        from cogniverse_agents.search.vespa_query import maxsim_profile_ranking
        from cogniverse_foundation.config.utils import RankingUnavailableError

        with pytest.raises(RankingUnavailableError) as caught:
            maxsim_profile_ranking("odd", self.CONFIG)

        assert str(caught.value).startswith(
            "default_ranking 'acoustic_similarity' of profile 'odd' is not one of "
            "its strategies. Available strategies: ['default', 'bm25_only',"
        )

    @pytest.mark.parametrize("config", [None, {}, {"backend": {"profiles": {}}}])
    def test_an_unconfigured_profile_is_refused(self, config):
        from cogniverse_agents.search.vespa_query import maxsim_profile_ranking

        with pytest.raises(ValueError) as caught:
            maxsim_profile_ranking("pages", config)

        assert str(caught.value) == (
            "Profile 'pages' is not configured; its ranking cannot be resolved. "
            "Configured profiles: []"
        )

    def test_query_inputs_follow_the_ranking(self):
        import numpy as np

        from cogniverse_agents.search.vespa_query import maxsim_query_inputs

        tokens = np.array([[0.5, -0.5] * 4, [-1.0] * 8], dtype=np.float32)
        qt = {"0": [0.5, -0.5] * 4, "1": [-1.0] * 8}
        qtb = {"0": [-86], "1": [0]}

        assert {
            ranking: maxsim_query_inputs(ranking, tokens)
            for ranking in ("bm25_only", "float_float", "binary_binary", "phased")
        } == {
            "bm25_only": {},
            "float_float": {"input.query(qt)": qt},
            "binary_binary": {"input.query(qtb)": qtb},
            "phased": {"input.query(qtb)": qtb, "input.query(qt)": qt},
        }

    def test_a_single_vector_stays_a_flat_list(self):
        import numpy as np

        from cogniverse_agents.search.vespa_query import maxsim_query_inputs

        vector = np.array([1.0] * 8, dtype=np.float32)

        assert maxsim_query_inputs("phased", vector) == {
            "input.query(qtb)": [-1],
            "input.query(qt)": [1.0] * 8,
        }

    def test_only_bm25_rankings_score_the_words(self):
        from cogniverse_agents.search.vespa_query import (
            MAXSIM_RANKING_INPUTS,
            ranking_scores_text,
        )

        assert {
            name for name in MAXSIM_RANKING_INPUTS if ranking_scores_text(name)
        } == {
            "bm25_only",
            "hybrid_float_bm25",
            "hybrid_binary_bm25",
        }
