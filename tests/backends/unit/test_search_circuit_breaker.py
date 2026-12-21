"""A down Vespa must trip the search breaker and fail fast, not retry-storm.

Vespa is load-bearing, so once the breaker opens ``search`` raises
CircuitOpenError immediately instead of dialing and burning its retries.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cogniverse_core.common.utils.circuit_breaker import (
    BreakerConfig,
    CircuitBreaker,
    CircuitOpenError,
)
from cogniverse_vespa.search_backend import VespaSearchBackend


@pytest.fixture(autouse=True)
def _reset():
    CircuitBreaker.reset_registry()
    yield
    CircuitBreaker.reset_registry()


def test_search_fast_fails_after_breaker_opens():
    backend = object.__new__(VespaSearchBackend)
    backend._search_breaker = CircuitBreaker.get(
        BreakerConfig(
            name="vespa_search:test", failure_threshold=2, reset_timeout_s=999
        )
    )
    calls = {"n": 0}

    def boom(_qd):
        calls["n"] += 1
        raise ConnectionError("vespa down")

    backend._search_retried = boom

    for _ in range(2):
        with pytest.raises(ConnectionError):
            backend.search({"query": "x"})
    assert calls["n"] == 2

    # Breaker open: the impl is not called again.
    with pytest.raises(CircuitOpenError):
        backend.search({"query": "x"})
    assert calls["n"] == 2


def test_success_keeps_breaker_closed():
    backend = object.__new__(VespaSearchBackend)
    backend._search_breaker = CircuitBreaker.get(
        BreakerConfig(name="vespa_search:test2", failure_threshold=2)
    )
    backend._search_retried = MagicMock(return_value=["result"])
    for _ in range(5):
        assert backend.search({"query": "x"}) == ["result"]


def test_breaker_counts_vespa_error():
    """pyvespa raises VespaError (a bare Exception, not a RequestException)
    for 4xx/5xx bodies and soft timeouts. The production breaker must count
    it, or the most common Vespa error shape never trips the breaker."""
    from unittest.mock import patch

    from vespa.exceptions import VespaError

    with (
        patch("cogniverse_vespa.search_backend.ConnectionPool"),
        patch("cogniverse_vespa.search_backend.SearchMetrics"),
    ):
        backend = VespaSearchBackend(
            config={"url": "http://localhost", "port": 1},
            is_schema_deployed=lambda _tenant_id, _base: False,
        )

    calls = {"n": 0}

    def soft_timeout(_qd):
        calls["n"] += 1
        raise VespaError("Timed out")

    backend._search_retried = soft_timeout

    # Production failure_threshold is 5: each VespaError must count.
    for _ in range(5):
        with pytest.raises(VespaError):
            backend.search({"query": "x"})
    assert calls["n"] == 5

    with pytest.raises(CircuitOpenError):
        backend.search({"query": "x"})
    assert calls["n"] == 5


def _production_backend() -> VespaSearchBackend:
    from unittest.mock import patch

    with (
        patch("cogniverse_vespa.search_backend.ConnectionPool"),
        patch("cogniverse_vespa.search_backend.SearchMetrics"),
    ):
        return VespaSearchBackend(
            config={"url": "http://localhost", "port": 1},
            is_schema_deployed=lambda _tenant_id, _base: False,
        )


def test_breaker_counts_a_refused_connection():
    """pyvespa's sync client raises httpr transport errors for a refused or
    hung connection; neither is a requests or builtin connection error, so
    the production breaker must name them or a down Vespa never trips it."""
    import httpr

    backend = _production_backend()
    calls = {"n": 0}

    def refused(_qd):
        calls["n"] += 1
        raise httpr.ConnectError("error sending request for url")

    backend._search_retried = refused
    for _ in range(5):
        with pytest.raises(httpr.ConnectError):
            backend.search({"query": "x"})
    with pytest.raises(CircuitOpenError):
        backend.search({"query": "x"})
    assert calls["n"] == 5


def test_breaker_does_not_count_a_query_out_of_time():
    from cogniverse_vespa.search_timeout import SearchTimedOut

    backend = _production_backend()
    calls = {"n": 0}

    def out_of_time(_qd):
        calls["n"] += 1
        raise SearchTimedOut(
            schema="image_embeddinggemma2_sv",
            ranking="float_binary",
            timeout_s=2.0,
            correlation_id="c",
        )

    backend._search_retried = out_of_time
    for _ in range(12):
        with pytest.raises(SearchTimedOut):
            backend.search({"query": "x"})
    assert calls["n"] == 12
