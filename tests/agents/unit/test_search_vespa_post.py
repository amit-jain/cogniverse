"""vespa_search_post retries transient failures and surfaces persistent ones.

The media search agents used to POST to Vespa with a bare requests.post and
turn any non-200 into an empty result — so a connection reset or 5xx during an
outage read as "no results" with no retry. This helper retries and raises on a
persistent 5xx / connection error so the outage is visible.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import requests

from cogniverse_agents.search.vespa_query import (
    HTTP_TIMEOUT_MARGIN_S,
    ranking_timeout_s,
    vespa_search_post,
)
from cogniverse_core.agents.base import AgentConfigurationError
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_vespa.search_timeout import SearchTimedOut

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _resp(status, text="ok"):
    return SimpleNamespace(status_code=status, text=text, json=lambda: {})


def test_200_returns_response():
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(200)
    ) as post:
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=2.0)
    assert resp.status_code == 200
    assert post.call_count == 1
    # endpoint trailing slash is normalized to a single /search/
    assert post.call_args.args[0] == "http://vespa:8080/search/"


def test_4xx_returned_without_retry():
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(400)
    ) as post:
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=2.0)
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
            vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=2.0)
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
            vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=2.0)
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
        resp = vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=2.0)
    assert resp.status_code == 200


def test_the_budget_is_sent_to_vespa_and_bounds_the_http_wait():
    params = {"yql": "x", "ranking.profile": "phased"}
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(200)
    ) as post:
        vespa_search_post("http://vespa:8080/", params, timeout_s=2.5)

    assert post.call_args_list == [
        call(
            "http://vespa:8080/search/",
            json={"yql": "x", "ranking.profile": "phased", "timeout": "2.5s"},
            timeout=7.5,
        )
    ]
    assert 2.5 + HTTP_TIMEOUT_MARGIN_S == 7.5
    assert params == {"yql": "x", "ranking.profile": "phased"}


def test_every_retry_carries_the_same_budget():
    with (
        patch("cogniverse_core.common.utils.retry.time.sleep", lambda *_: None),
        patch(
            "cogniverse_agents.search.vespa_query.requests.post",
            return_value=_resp(503, "unavailable"),
        ) as post,
    ):
        with pytest.raises(requests.HTTPError):
            vespa_search_post("http://vespa:8080", {"yql": "x"}, timeout_s=5)

    assert (
        post.call_args_list
        == [
            call(
                "http://vespa:8080/search/",
                json={"yql": "x", "timeout": "5.0s"},
                timeout=10.0,
            )
        ]
        * 3
    )


def test_a_timed_out_query_names_the_budget_it_was_sent_with():
    out_of_time = SimpleNamespace(
        status_code=504,
        text="",
        json=lambda: {
            "root": {"errors": [{"code": 12, "summary": "Timed out", "message": ""}]}
        },
    )
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=out_of_time
    ) as post:
        with pytest.raises(SearchTimedOut) as raised:
            vespa_search_post(
                "http://vespa:8080",
                {"yql": "x", "model.restrict": "pages_acme", "ranking.profile": "deep"},
                timeout_s=3,
                correlation_id="document_agent:acme",
            )

    timed_out = raised.value
    assert (
        timed_out.schema,
        timed_out.ranking,
        timed_out.timeout_s,
        timed_out.correlation_id,
    ) == ("pages_acme", "deep", 3.0, "document_agent:acme")
    assert type(timed_out.timeout_s) is float
    assert post.call_count == 1


@pytest.mark.parametrize(
    ("positional", "message"),
    [
        (
            (),
            "vespa_search_post() missing 1 required keyword-only argument: 'timeout_s'",
        ),
        (
            (10,),
            "vespa_search_post() takes 2 positional arguments but 3 were given",
        ),
    ],
)
def test_a_query_without_a_named_budget_is_refused_unsent(positional, message):
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(200)
    ) as post:
        with pytest.raises(TypeError) as refused:
            vespa_search_post("http://vespa:8080", {"yql": "x"}, *positional)

    assert str(refused.value) == message
    assert post.call_count == 0


def test_a_query_carrying_its_own_timeout_is_refused_unsent():
    with patch(
        "cogniverse_agents.search.vespa_query.requests.post", return_value=_resp(200)
    ) as post:
        with pytest.raises(ValueError) as refused:
            vespa_search_post(
                "http://vespa:8080", {"yql": "x", "timeout": "1ms"}, timeout_s=2.0
            )

    assert str(refused.value) == (
        "Query parameters carry timeout='1ms'; the query's time budget is the "
        "timeout_s argument"
    )
    assert post.call_count == 0


class TestRankingBudget:
    """The budget an agent's query gets from its schema loader's folder."""

    def test_the_budget_is_the_one_the_loaders_folder_declares(self, tmp_path):
        import json

        (tmp_path / "pages_schema.json").write_text(
            json.dumps(
                {
                    "name": "pages",
                    "document": {
                        "fields": [{"name": "embedding", "type": "tensor<float>(v[8])"}]
                    },
                    "rank_profiles": [
                        {"name": "quick", "first_phase": "bm25(title)", "timeout": 0.5},
                        {"name": "deep", "first_phase": "bm25(title)", "timeout": 9},
                    ],
                }
            )
        )
        loader = FilesystemSchemaLoader(tmp_path)

        assert (
            ranking_timeout_s(loader, "pages", "quick"),
            ranking_timeout_s(loader, "pages", "deep"),
        ) == (0.5, 9.0)

    @pytest.mark.parametrize(
        ("schema_loader", "named"),
        [(None, "NoneType"), ({"base_path": "configs/schemas"}, "dict")],
    )
    def test_a_loader_without_a_schema_folder_is_refused(self, schema_loader, named):
        with pytest.raises(AgentConfigurationError) as refused:
            ranking_timeout_s(schema_loader, "document_visual", "phased")

        assert str(refused.value) == (
            "The time budget of ranking 'phased' of schema 'document_visual' is "
            "read from the schema folder of a FilesystemSchemaLoader; the agent's "
            f"schema_loader is a {named}"
        )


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

    @staticmethod
    def _shipped_inputs(schema_name: str) -> dict:
        """``{ranking: query tensors it reads}`` of a shipped schema."""
        import json
        from pathlib import Path

        schemas = Path(__file__).parents[3] / "configs" / "schemas"
        schema = json.loads((schemas / f"{schema_name}_schema.json").read_text())
        return {
            rank_profile["name"]: tuple(
                entry["name"][len("query(") : -1]
                for entry in rank_profile.get("inputs", [])
            )
            for rank_profile in schema["rank_profiles"]
        }

    @pytest.mark.parametrize(
        "schema_name",
        [
            "document_text",
            pytest.param("document_visual", marks=pytest.mark.colpali),
            pytest.param("image_colpali_mv", marks=pytest.mark.colpali),
        ],
    )
    def test_the_table_matches_every_shipped_maxsim_schema(self, schema_name):
        from cogniverse_agents.search.vespa_query import MAXSIM_RANKING_INPUTS

        assert self._shipped_inputs(schema_name) == MAXSIM_RANKING_INPUTS

    def test_the_table_covers_every_ranking_of_the_page_band_schema(self):
        """The page-band schema declares four of the table's rankings and
        reads the same tensors for each."""
        from cogniverse_agents.search.vespa_query import MAXSIM_RANKING_INPUTS

        shipped = self._shipped_inputs("document_pplx_page_mv")

        assert shipped == {
            ranking: MAXSIM_RANKING_INPUTS[ranking]
            for ranking in ("default", "bm25_only", "binary_binary", "float_binary")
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
