"""A Vespa soft timeout (HTTP 200 + root.errors) must fail the search.

Vespa reports query timeouts and container errors as HTTP 200 with a
``root.errors`` list and partial or empty ``root.children``. pyvespa's
``VespaQueryResponse.hits`` is just ``root.children`` and its
``raise_for_status`` returns early on 200, so consuming hits without
checking ``root.errors`` turned a degraded backend into "no results"
recorded as a SUCCESSFUL search — no retry, no breaker signal, green
metrics. Every ranking strategy defaults to a 2s query timeout, so any
slow query hits this path.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from vespa.exceptions import VespaError
from vespa.io import VespaQueryResponse

from cogniverse_core.common.utils.circuit_breaker import CircuitBreaker
from cogniverse_core.common.utils.retry import RetryConfig
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_vespa import search_backend as sb_module
from cogniverse_vespa.search_backend import VespaConnection, VespaSearchBackend
from cogniverse_vespa.search_timeout import SearchTimedOut
from tests.utils.vespa_test_helpers import NON_IDEAL_STATE_ANSWER


def _shipped_video_schema_name() -> str:
    """The schema name of a shipped video profile, read from configs."""
    config = json.loads(Path("configs/config.json").read_text())
    for profile_name, profile in config["backend"]["profiles"].items():
        if str(profile.get("type") or "").lower() != "video":
            continue
        schema_name = profile.get("schema_name", profile_name)
        if (Path("configs/schemas") / f"{schema_name}_schema.json").is_file():
            return schema_name
    raise AssertionError("no shipped video profile with an on-disk schema")


_RETRY_SCHEMA_NAME = _shipped_video_schema_name()


@pytest.fixture(autouse=True)
def _reset_breakers():
    CircuitBreaker.reset_registry()
    yield
    CircuitBreaker.reset_registry()


def _soft_timeout_body(children: list | None = None) -> dict:
    return {
        "root": {
            "id": "toplevel",
            "relevance": 1.0,
            "errors": [
                {
                    "code": 12,
                    "summary": "Timed out",
                    "source": "content",
                    "message": "Query timed out after 2.0s.",
                }
            ],
            "coverage": {
                "coverage": 40,
                "documents": 123,
                "degraded": {"timeout": True},
            },
            "children": children or [],
        }
    }


def _hit(doc_id: str, relevance: float) -> dict:
    return {
        "id": f"id:video:video_test::{doc_id}",
        "relevance": relevance,
        "fields": {"video_id": doc_id, "text": "some content"},
    }


def _clean_body() -> dict:
    return {
        "root": {
            "id": "toplevel",
            "relevance": 1.0,
            "fields": {"totalCount": 2},
            "coverage": {"coverage": 100, "documents": 2},
            "children": [_hit("doc1", 0.9), _hit("doc2", 0.8)],
        }
    }


def _response(body: dict) -> VespaQueryResponse:
    return VespaQueryResponse(
        json=body, status_code=200, url="http://localhost:8080/search/"
    )


@pytest.mark.parametrize(
    "children",
    [[], [_hit("partial1", 0.5)]],
    ids=["empty_children", "partial_children"],
)
def test_process_results_raises_on_root_errors(children):
    """200 + root.errors is a failed query, whether or not partial hits came back."""
    backend = object.__new__(VespaSearchBackend)

    with pytest.raises(VespaError) as exc_info:
        backend._process_results(
            _response(_soft_timeout_body(children)), "corr-1", "video"
        )

    assert "Timed out" in str(exc_info.value)


def test_process_results_parses_clean_response():
    """Pin the happy path: 200 with children and no errors parses fully."""
    backend = object.__new__(VespaSearchBackend)

    results = backend._process_results(_response(_clean_body()), "corr-2", "video")

    assert [r.score for r in results] == [0.9, 0.8]
    assert [r.document.id for r in results] == ["doc1", "doc2"]


@pytest.mark.parametrize("reported_under", ["matchfeatures", "summaryfeatures"])
def test_a_hit_carries_the_closeness_its_rank_profile_reports(reported_under):
    """Vespa names the feature without the space the schema writes it with,
    and a grouped search returns the summary features only; a hit whose rank
    profile reports none has no similarity. The features stay out of the
    document's metadata."""
    backend = object.__new__(VespaSearchBackend)
    body = _clean_body()
    body["root"]["children"][0]["fields"][reported_under] = {
        "closeness(field,embedding)": 0.608,
        "bm25(title)": 3.2,
    }

    results = backend._process_results(_response(body), "corr-close", "document")

    assert [(r.document.id, r.score, r.similarity) for r in results] == [
        ("doc1", 0.9, 0.608),
        ("doc2", 0.8, None),
    ]
    assert [r.to_dict().get("similarity", "absent") for r in results] == [
        0.608,
        "absent",
    ]
    assert reported_under not in results[0].document.metadata


@pytest.mark.parametrize("reported_under", ["matchfeatures", "summaryfeatures"])
@pytest.mark.parametrize(
    "feature",
    [sb_module.EMBEDDING_CLOSENESS_FEATURE, sb_module.FLOAT_BINARY_SIMILARITY_FEATURE],
)
def test_a_hit_names_the_feature_its_similarity_was_reported_under(
    feature, reported_under
):
    """Two rankings report a similarity on two scales, so a hit says which
    feature measured its own; a hit whose rank profile reports neither names
    none."""
    backend = object.__new__(VespaSearchBackend)
    body = _clean_body()
    body["root"]["children"][0]["fields"][reported_under] = {
        feature: 11.4,
        "distance(field,embedding_binary)": 212.0,
    }

    results = backend._process_results(_response(body), "corr-measure", "video")

    assert sb_module.SIMILARITY_FEATURES == (
        "closeness(field,embedding)",
        "float_binary_similarity",
    )
    assert [
        (r.document.id, r.score, r.similarity, r.similarity_measure) for r in results
    ] == [("doc1", 0.9, 11.4, feature), ("doc2", 0.8, None, None)]
    assert [
        (r.to_dict().get("similarity"), r.to_dict().get("similarity_measure"))
        for r in results
    ] == [(11.4, feature), (None, None)]


def test_a_hit_reporting_two_similarities_is_refused():
    """One similarity ranks a hit beside another search's; a rank profile
    that reports both leaves no telling which."""
    backend = object.__new__(VespaSearchBackend)
    body = _clean_body()
    body["root"]["children"][0]["fields"]["summaryfeatures"] = {
        "closeness(field,embedding)": 0.6,
        "float_binary_similarity": 11.4,
    }

    with pytest.raises(ValueError) as refused:
        backend._process_results(_response(body), "corr-two", "video")

    assert str(refused.value) == (
        "Vespa hit reports several similarities: "
        "['closeness(field,embedding)', 'float_binary_similarity']"
    )


def _shipped_rank_profiles() -> dict:
    """Every shipped rank profile, by (schema, rank profile), with the
    schema's fields."""
    found = {}
    for path in sorted(Path("configs/schemas").glob("*_schema.json")):
        schema = json.loads(path.read_text())
        fields = {field["name"]: field for field in schema["document"]["fields"]}
        for profile in schema.get("rank_profiles", []):
            found[(schema["name"], profile["name"])] = (profile, fields)
    return found


def _reported(profile: dict) -> list:
    """The similarity features ``profile`` reports, as Vespa names them."""
    listed = [*profile.get("summary_features", []), *profile.get("match_features", [])]
    return sorted(
        {name.replace(" ", "") for name in listed} & set(sb_module.SIMILARITY_FEATURES)
    )


FLOAT_BINARY_EXPRESSION = "sum(query(qt) * unpack_binary_representation, v)"


def _last_phase(profile: dict) -> str:
    return (
        profile["second_phase"]["expression"]
        if "second_phase" in profile
        else profile.get("first_phase", "")
    )


def _ranks_by_float_binary(profile: dict) -> bool:
    """True when ``profile`` orders its hits by the query's float vector
    against the stored sign bits, written inline or as a function."""
    functions = {f["name"]: f["expression"] for f in profile.get("functions", [])}
    last = _last_phase(profile)
    return functions.get(last, last) == FLOAT_BINARY_EXPRESSION


def test_the_shipped_video_and_photo_rankings_by_float_binary_report_it():
    """A video's score is compared with a photo's under this one name, so in
    every video and photo schema it is the same expression over the same
    vectors, reported by exactly the rankings that order their hits by it."""
    feature = sb_module.FLOAT_BINARY_SIMILARITY_FEATURE
    backend = json.loads(Path("configs/config.json").read_text())["backend"]
    media_schemas = {
        profile["schema_name"]
        for profile in backend["profiles"].values()
        if profile["type"] in ("video", "image")
    }
    shipped = _shipped_rank_profiles()
    reporting = {
        key: found
        for key, found in shipped.items()
        if feature in found[0].get("summary_features", [])
    }

    assert sorted(reporting) == sorted(
        key
        for key, (profile, _) in shipped.items()
        if key[0] in media_schemas and _ranks_by_float_binary(profile)
    )
    defaults = [
        backend["profiles"][backend["default_profiles"][source]["profile"]]
        for source in ("video", "image")
    ]
    assert [
        (profile["schema_name"], profile["default_ranking"]) in reporting
        for profile in defaults
    ] == [True, True]
    for key, (profile, fields) in reporting.items():
        functions = {f["name"]: f["expression"] for f in profile["functions"]}
        inputs = {i["name"]: i["type"] for i in profile["inputs"]}
        assert (
            key,
            _last_phase(profile),
            functions[feature],
            functions["unpack_binary_representation"],
            inputs["query(qt)"],
            fields["embedding_binary"]["type"],
        ) == (
            key,
            feature,
            FLOAT_BINARY_EXPRESSION,
            "2*unpack_bits(attribute(embedding_binary)) - 1",
            "tensor<float>(v[768])",
            "tensor<int8>(v[96])",
        )


@pytest.mark.parametrize(
    ("profile", "ranks_by_it"),
    [
        ({"first_phase": FLOAT_BINARY_EXPRESSION}, True),
        (
            {
                "first_phase": "closeness(field, embedding_binary)",
                "second_phase": {"expression": FLOAT_BINARY_EXPRESSION},
            },
            True,
        ),
        (
            {
                "first_phase": "float_binary_similarity",
                "functions": [
                    {
                        "name": "float_binary_similarity",
                        "expression": FLOAT_BINARY_EXPRESSION,
                    }
                ],
            },
            True,
        ),
        (
            {
                "first_phase": FLOAT_BINARY_EXPRESSION,
                "second_phase": {"expression": "nativeRank(title)"},
            },
            False,
        ),
        ({"first_phase": "closeness(field, embedding_binary)"}, False),
        ({"inherits": "phased"}, False),
    ],
)
def test_a_ranking_by_float_binary_is_told_from_its_last_phase(profile, ranks_by_it):
    assert _ranks_by_float_binary(profile) is ranks_by_it


def test_no_shipped_ranking_reports_two_similarities():
    several = {
        key: _reported(profile)
        for key, (profile, _) in _shipped_rank_profiles().items()
        if len(_reported(profile)) > 1
    }

    assert several == {}


@pytest.mark.parametrize(
    ("query_type", "expected"),
    [
        ("video", "video"),
        ("document", "document"),
        ("memory", "document"),
        ("wiki", "document"),
    ],
)
def test_process_results_preserves_query_content_type(query_type, expected):
    backend = object.__new__(VespaSearchBackend)

    results = backend._process_results(
        _response(_clean_body()), "corr-type", query_type
    )

    assert [result.document.content_type.value for result in results] == [
        expected,
        expected,
    ]


def test_process_results_raises_on_degraded_coverage_without_errors():
    """Partial content-node coverage is not a successful search result."""
    body = _clean_body()
    body["root"]["coverage"] = {
        "coverage": 60,
        "documents": 2,
        "degraded": {"timeout": True},
    }
    backend = object.__new__(VespaSearchBackend)

    with pytest.raises(VespaError, match="coverage degraded"):
        backend._process_results(_response(body), "corr-3", "video")


@pytest.mark.parametrize(
    ("hit", "message"),
    [
        ({"relevance": 0.7, "fields": {"text": "missing id"}}, "non-empty id"),
        (
            {"id": "id:content:video_test::doc1", "relevance": 0.7, "fields": []},
            "fields must be a mapping",
        ),
    ],
)
def test_process_results_rejects_malformed_hits(hit, message):
    body = _clean_body()
    body["root"]["children"] = [hit]
    backend = object.__new__(VespaSearchBackend)

    with pytest.raises(ValueError, match=message):
        backend._process_results(_response(body), "corr-malformed", "video")


def test_process_results_rejects_missing_response():
    backend = object.__new__(VespaSearchBackend)

    with pytest.raises(VespaError, match="missing a hits collection"):
        backend._process_results(None, "corr-empty", "video")


def test_process_results_rejects_response_without_json_body():
    backend = object.__new__(VespaSearchBackend)
    response = MagicMock(spec=["hits"])
    response.hits = []

    with pytest.raises(VespaError, match="missing get_json"):
        backend._process_results(response, "corr-no-json", "video")


def test_process_results_rejects_hit_without_relevance():
    body = _clean_body()
    body["root"]["children"] = [
        {
            "id": "id:content:video_test::doc1",
            "fields": {"text": "missing relevance"},
        }
    ]
    backend = object.__new__(VespaSearchBackend)

    with pytest.raises(ValueError, match="relevance"):
        backend._process_results(_response(body), "corr-no-relevance", "video")


@pytest.mark.parametrize(
    "body",
    [
        _soft_timeout_body(),
        {
            "root": {
                "coverage": {
                    "coverage": 50,
                    "documents": 2,
                    "degraded": {"timeout": True},
                },
                "children": [],
            }
        },
    ],
    ids=["root_errors", "degraded_coverage"],
)
def test_connection_health_rejects_soft_failures(body):
    connection = object.__new__(VespaConnection)
    connection.connection_id = "health-probe"
    connection.is_healthy = True
    connection._sync = MagicMock()
    connection._sync.query.return_value = _response(body)

    assert connection.health_check() is False
    assert connection.is_healthy is False


@pytest.mark.parametrize(
    "response",
    [
        MagicMock(
            spec=["get_json"],
            get_json=MagicMock(return_value=_clean_body()),
        ),
        MagicMock(
            spec=["status_code", "get_json"],
            status_code=200,
            get_json=MagicMock(return_value={}),
        ),
        MagicMock(spec=["status_code"], status_code=200),
    ],
    ids=["missing_status", "missing_root", "missing_get_json"],
)
def test_connection_health_rejects_malformed_responses(response):
    connection = object.__new__(VespaConnection)
    connection.connection_id = "health-probe"
    connection.is_healthy = True
    connection._sync = MagicMock()
    connection._sync.query.return_value = response

    assert connection.health_check() is False
    assert connection.is_healthy is False


def test_backend_health_rejects_false_connection_probe():
    connection = MagicMock()
    connection.health_check.return_value = False
    checkout = MagicMock()
    checkout.__enter__.return_value = connection
    backend = object.__new__(VespaSearchBackend)
    backend.pool = MagicMock()
    backend.pool.get_connection.return_value = checkout
    backend.schema_name = "video_acme_acme"
    backend.get_metrics = MagicMock(return_value={})

    health = backend.health_check()

    assert health["status"] == "degraded"
    assert health["components"]["vespa"] == "unhealthy: health probe returned false"


def _backend_answering(body: dict, monkeypatch) -> VespaSearchBackend:
    backend = VespaSearchBackend(
        config={
            "url": "http://localhost",
            "port": 8080,
            "profiles": {"p1": {"type": "video", "schema_name": _RETRY_SCHEMA_NAME}},
        },
        enable_connection_pool=False,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        is_schema_deployed=lambda _tenant_id, base: base in {_RETRY_SCHEMA_NAME},
    )
    backend.vespa = MagicMock()
    backend.vespa.query.return_value = _response(body)
    monkeypatch.setattr(
        sb_module,
        "_RANKING_STRATEGIES_CACHE",
        {_RETRY_SCHEMA_NAME: {"bm25": {"needs_text_query": True, "timeout": 2.0}}},
    )
    import cogniverse_core.common.utils.retry as retry_module

    monkeypatch.setattr(retry_module.time, "sleep", lambda _s: None)
    return backend


_QUERY = {
    "query": "cat videos",
    "type": "video",
    "profile": "p1",
    "tenant_id": "acme",
    "strategy": "bm25",
}


def test_search_raises_a_timed_out_answer_once_and_records_the_failure(
    monkeypatch,
):
    """A soft timeout is the query's own cost: one attempt, raised as
    SearchTimedOut naming the schema, ranking and budget, recorded as a
    failed search, never as a success."""
    backend = _backend_answering(_soft_timeout_body(), monkeypatch)

    with pytest.raises(SearchTimedOut) as raised:
        backend.search(dict(_QUERY))

    assert (raised.value.schema, raised.value.ranking, raised.value.timeout_s) == (
        f"{_RETRY_SCHEMA_NAME}_acme_acme",
        "bm25",
        2.0,
    )
    assert backend.vespa.query.call_count == 1
    assert backend.metrics.total_searches == 1
    assert backend.metrics.failed_searches == 1
    assert backend.metrics.successful_searches == 0
    assert backend.metrics.error_types["SearchTimedOut"] == 1


def test_search_retries_a_degraded_answer_and_records_failures(monkeypatch):
    """An answer degraded by a node outside its ideal state is an endpoint
    fault: retried max_attempts times, every attempt recorded as a failed
    search, never as a success."""
    backend = _backend_answering(NON_IDEAL_STATE_ANSWER, monkeypatch)

    with pytest.raises(VespaError):
        backend.search(dict(_QUERY))

    assert backend.vespa.query.call_count == 3
    assert backend.metrics.total_searches == 3
    assert backend.metrics.failed_searches == 3
    assert backend.metrics.successful_searches == 0
    assert backend.metrics.error_types["VespaError"] == 3


def test_search_honors_constructor_retry_configuration(monkeypatch):
    backend = VespaSearchBackend(
        config={
            "url": "http://localhost",
            "port": 8080,
            "profiles": {"p1": {"type": "video", "schema_name": _RETRY_SCHEMA_NAME}},
        },
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        retry_config=RetryConfig(
            max_attempts=2,
            initial_delay=0,
            jitter=False,
            exceptions=(VespaError,),
        ),
        enable_connection_pool=False,
        is_schema_deployed=lambda _tenant_id, base: base in {_RETRY_SCHEMA_NAME},
    )
    backend.vespa = MagicMock()
    backend.vespa.query.return_value = _response(NON_IDEAL_STATE_ANSWER)
    monkeypatch.setattr(
        sb_module,
        "_RANKING_STRATEGIES_CACHE",
        {_RETRY_SCHEMA_NAME: {"bm25": {"needs_text_query": True}}},
    )

    with pytest.raises(VespaError):
        backend.search(
            {
                "query": "cat videos",
                "type": "video",
                "profile": "p1",
                "tenant_id": "acme",
                "strategy": "bm25",
            }
        )

    assert backend.vespa.query.call_count == 2
    assert backend.metrics.total_searches == 2
