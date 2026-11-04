"""``_build_filter_conditions`` must produce well-formed YQL for every
input shape Vespa expects. Three bugs in one site:

* Range bounds were interpolated unquoted, so an ISO string ``"2024-01-01"``
  in ``{"gte": ...}`` became ``ts >= 2024-01-01`` (Vespa 400).
* ``None`` filter values silently became ``field contains "None"`` —
  filtering on the literal word ``None``.
* NaN/Inf numeric values became ``field = nan`` (malformed YQL).
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from cogniverse_vespa.search_backend import VespaSearchBackend, _yql_scalar
from tests.utils.http_fault_proxy import InterceptFaultProxy


@pytest.fixture
def backend() -> VespaSearchBackend:
    # The method only reads self._build_filter_conditions's argument; bypass
    # __init__ since the real one needs a full BackendConfig.
    return object.__new__(VespaSearchBackend)


def test_string_value_uses_yql_quote(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"user_id": "alice"}) == (
        'user_id contains "alice"'
    )


def test_embedded_double_quote_escaped(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"user_id": 'al"ice'}) == (
        'user_id contains "al\\"ice"'
    )


def test_none_value_drops_filter_instead_of_matching_literal_none(
    backend: VespaSearchBackend,
) -> None:
    assert backend._build_filter_conditions({"user_id": None}) == ""


def test_none_alongside_real_filter_drops_only_the_none(
    backend: VespaSearchBackend,
) -> None:
    assert (
        backend._build_filter_conditions({"user_id": None, "agent_id": "bot"})
        == 'agent_id contains "bot"'
    )


def test_int_equality_is_unquoted_number(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"count": 42}) == "count = 42"


def test_bool_lowercase(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"active": True}) == "active = true"
    assert backend._build_filter_conditions({"active": False}) == "active = false"


def test_range_numeric_bounds_unquoted(backend: VespaSearchBackend) -> None:
    out = backend._build_filter_conditions({"ts": {"gte": 100, "lte": 200}})
    assert out == "ts >= 100 AND ts <= 200"


def test_range_string_bound_is_quoted(backend: VespaSearchBackend) -> None:
    """ISO timestamp strings must be quoted in the YQL."""
    out = backend._build_filter_conditions({"ts": {"gte": "2024-01-01"}})
    assert out == 'ts >= "2024-01-01"'


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numeric_raises(backend: VespaSearchBackend, bad: float) -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        backend._build_filter_conditions({"score": bad})


def test_non_finite_range_bound_raises(backend: VespaSearchBackend) -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        backend._build_filter_conditions({"score": {"gte": float("nan")}})


def test_multiple_filters_joined_with_and(backend: VespaSearchBackend) -> None:
    out = backend._build_filter_conditions({"user_id": "alice", "agent_id": "bot"})
    assert out == 'user_id contains "alice" AND agent_id contains "bot"'


def test_yql_scalar_helper_round_trips() -> None:
    assert _yql_scalar(5, "x") == "5"
    assert _yql_scalar(5.0, "x") == "5.0"
    assert _yql_scalar(True, "x") == "true"
    assert _yql_scalar("hello", "x") == '"hello"'


def test_yql_scalar_coerces_numpy_float(backend: VespaSearchBackend) -> None:
    """np.float64 is a float subclass; repr would emit ``np.float64(0.5)``."""
    assert _yql_scalar(np.float64(0.5), "score") == "0.5"


def test_yql_scalar_coerces_numpy_int(backend: VespaSearchBackend) -> None:
    """np.int64 is not an int subclass; without coercion it becomes ``"5"``."""
    assert _yql_scalar(np.int64(5), "count") == "5"


def test_numpy_int_equality_is_unquoted_number(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"count": np.int64(5)}) == "count = 5"


def test_numpy_float_equality_is_unquoted_number(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"score": np.float64(0.5)}) == "score = 0.5"


def test_numpy_bool_lowercase(backend: VespaSearchBackend) -> None:
    assert (
        backend._build_filter_conditions({"active": np.bool_(True)}) == "active = true"
    )


def test_numpy_range_bounds_unquoted(backend: VespaSearchBackend) -> None:
    out = backend._build_filter_conditions(
        {"ts": {"gte": np.int64(100), "lte": np.float64(200.0)}}
    )
    assert out == "ts >= 100 AND ts <= 200.0"


def test_non_finite_numpy_float_raises(backend: VespaSearchBackend) -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        backend._build_filter_conditions({"score": np.float64("nan")})


@contextmanager
def _visit_endpoint(*pages):
    """A real HTTP endpoint answering the n-th visit request with
    ``pages[n]`` (status, body), recording every request; the backend is
    pointed at it."""
    answers = list(pages)
    with InterceptFaultProxy(
        "http://127.0.0.1:9", lambda _method, _path, _body: answers.pop(0)
    ) as endpoint:
        backend = object.__new__(VespaSearchBackend)
        backend.backend_url = "http://127.0.0.1"
        backend.backend_port = endpoint.port
        backend.schema_name = "video_frame"
        yield backend, endpoint


def _visit_params(endpoint) -> list[dict[str, str]]:
    return [
        {name: values[0] for name, values in parse_qs(urlsplit(path).query).items()}
        for _method, path, _body in endpoint.requests
    ]


def test_export_embeddings_escapes_filter_values_in_selection() -> None:
    """The visit ``selection`` carries the filter and escapes quotes in values."""
    with _visit_endpoint((200, {"documents": []})) as (backend, endpoint):
        backend.export_embeddings(
            schema="code_lateon_mv",
            filters={"video_id": 'a"b', "count": 5},
            include_embeddings=False,
        )

    assert [params["selection"] for params in _visit_params(endpoint)] == [
        'code_lateon_mv.video_id == "a\\"b" and code_lateon_mv.count == 5'
    ]


def test_export_embeddings_no_filters_selects_true() -> None:
    with _visit_endpoint((200, {"documents": []})) as (backend, endpoint):
        backend.export_embeddings(schema="video_frame", include_embeddings=False)

    assert [params["selection"] for params in _visit_params(endpoint)] == ["true"]


def test_export_embeddings_raises_on_initial_visit_failure() -> None:
    with (
        _visit_endpoint((503, {"message": "overloaded"})) as (backend, endpoint),
        pytest.raises(RuntimeError, match="HTTP 503.*video_frame/docid"),
    ):
        backend.export_embeddings(schema="video_frame")

    assert len(endpoint.requests) == 1


def test_export_embeddings_raises_instead_of_returning_partial_prefix() -> None:
    first_page = {
        "documents": [{"id": "id:content:video_frame::first", "fields": {"value": 1}}],
        "continuation": "next-page",
    }
    with (
        _visit_endpoint((200, first_page), (504, {})) as (backend, endpoint),
        pytest.raises(RuntimeError, match="HTTP 504.*video_frame/docid"),
    ):
        backend.export_embeddings(schema="video_frame")

    assert [params.get("continuation") for params in _visit_params(endpoint)] == [
        None,
        "next-page",
    ]


def test_export_embeddings_reads_past_a_page_with_no_matching_documents() -> None:
    """A filtered visit answers pages with no documents and a continuation
    while it walks buckets holding no match; the visit goes on."""
    matched = {"id": "id:content:video_frame::later", "fields": {"value": 2}}
    with _visit_endpoint(
        (200, {"documents": [], "continuation": "bucket-2"}),
        (200, {"documents": [matched]}),
    ) as (backend, endpoint):
        documents = backend.export_embeddings(
            schema="video_frame", filters={"value": 2}
        )

    assert documents == [{"id": "id:content:video_frame::later", "value": 2}]
    assert [params.get("continuation") for params in _visit_params(endpoint)] == [
        None,
        "bucket-2",
    ]


def test_a_page_cut_short_raises_naming_the_page() -> None:
    page = json.dumps(
        {
            "documents": [
                {"id": "id:content:video_frame::first", "fields": {"value": 1}}
            ],
            "continuation": "next-page",
        }
    ).encode()
    with (
        _visit_endpoint((200, page[: len(page) - 30])) as (backend, _endpoint),
        pytest.raises(RuntimeError) as raised,
    ):
        list(backend.iter_documents(schema="video_frame"))

    assert str(raised.value).startswith(
        f"Vespa embedding export could not read the page of "
        f"http://127.0.0.1:{backend.backend_port}/document/v1/content/"
        "video_frame/docid after continuation None: "
    )


@pytest.mark.parametrize(
    "bad_key",
    [
        'foo contains "x") or true or (1',
        "a b",
        'a"b',
        "a)b",
        "1field",
        "",
    ],
)
def test_injection_filter_key_rejected(
    backend: VespaSearchBackend, bad_key: str
) -> None:
    # Filter values are escaped, but the key is interpolated raw into the
    # YQL where-clause; a key carrying YQL syntax must be rejected, not run.
    with pytest.raises(ValueError, match="Invalid filter field name"):
        backend._build_filter_conditions({bad_key: "y"})


def test_legitimate_filter_keys_unchanged(backend: VespaSearchBackend) -> None:
    assert backend._build_filter_conditions({"user_id": "alice"}) == (
        'user_id contains "alice"'
    )
    # Dotted struct-field access stays valid.
    assert backend._build_filter_conditions({"metadata.tag": "x"}) == (
        'metadata.tag contains "x"'
    )
