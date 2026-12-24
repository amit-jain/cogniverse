"""Config reads distinguish successful absence from backend degradation.

Public config reads use Document v1 reads and visits and propagate transport
failures.
Query-backed maintenance operations still reject HTTP-200 soft timeouts with
root errors or degraded coverage instead of reporting empty state.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import requests

import cogniverse_vespa.config.config_store as config_store_module
from cogniverse_sdk.interfaces.config_store import (
    ConfigEntry,
    ConfigScope,
    ConfigStoreUnavailableError,
)
from cogniverse_vespa._vespa_factory import VespaQueryDegraded
from cogniverse_vespa.config.config_store import VespaConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _FakeQueryResponse:
    """Faithful stand-in for pyvespa's VespaQueryResponse.

    ``hits`` mirrors ``root.children`` and ``get_json`` exposes the raw
    JSON body the same way pyvespa does, so degraded detection sees the
    real contract (root.errors + coverage.degraded).
    """

    def __init__(self, json_body):
        self._json = json_body

    @property
    def hits(self):
        return self._json.get("root", {}).get("children", [])

    def get_json(self):
        return self._json


class _FakeVespaApp:
    def __init__(self, response):
        self._response = response
        self.url = "http://localhost:8080"

    def get_document_v1_path(self, id, schema, namespace):
        return f"/document/v1/{namespace}/{schema}/docid/{id}"

    def query(self, yql=None, **kwargs):
        return self._response


def _soft_timeout_response():
    return _FakeQueryResponse(
        {
            "root": {
                "errors": [{"code": 12, "summary": "Timeout"}],
                "coverage": {"degraded": {"timeout": True}},
                "children": [],
            }
        }
    )


def _non_ideal_state_response():
    return _FakeQueryResponse(
        {
            "root": {
                "id": "toplevel",
                "relevance": 1.0,
                "fields": {"totalCount": 0},
                "coverage": {
                    "coverage": 97,
                    "documents": 36,
                    "degraded": {
                        "match-phase": False,
                        "timeout": False,
                        "adaptive-timeout": False,
                        "non-ideal-state": True,
                    },
                    "full": False,
                    "nodes": 1,
                    "results": 1,
                    "resultsFull": 0,
                },
            }
        }
    )


def _clean_absent_response():
    return _FakeQueryResponse(
        {
            "root": {
                "coverage": {"coverage": 100, "full": True},
                "children": [],
            }
        }
    )


def _healthy_hit_response():
    now = datetime(2026, 7, 20, 12, 0, 0, tzinfo=timezone.utc).isoformat()
    return _FakeQueryResponse(
        {
            "root": {
                "coverage": {"coverage": 100, "full": True},
                "children": [
                    {
                        "fields": {
                            "config_id": "acme:system:system:poll_state",
                            "tenant_id": "acme",
                            "scope": "system",
                            "service": "system",
                            "config_key": "poll_state",
                            "config_value": '{"last_run": 42}',
                            "version": 7,
                            "created_at": now,
                            "updated_at": now,
                        }
                    }
                ],
            }
        }
    )


def _missing_response():
    response = requests.Response()
    response.status_code = 404
    return response


def _store_with(response):
    return VespaConfigStore(vespa_app=_FakeVespaApp(response))


class _FakeVisitResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _visit_payload(fields=None):
    documents = [] if fields is None else [{"id": "id:config::entry", "fields": fields}]
    return {"documents": documents}


def _healthy_fields():
    return _healthy_hit_response().hits[0]["fields"]


def _visit_only(payload):
    """Answers a visit with ``payload``; no document is stored under any id, a
    version counter included, so a latest read comes down to that visit."""

    def get(url, params, timeout):
        if url.endswith("/docid/"):
            return _FakeVisitResponse(payload)
        return _missing_response()

    return get


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.current = start

    def monotonic(self) -> float:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.current += seconds


def _expected_visit_failure_message(
    attempts: int, elapsed: float, error: Exception, *, operation: str = "visit"
) -> str:
    return (
        f"Failed to read Vespa config {operation} after "
        f"{attempts} attempts over {elapsed:.3f}s: {type(error).__name__}: {error}"
    )


def test_get_config_raises_on_document_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )

    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.Timeout("read timed out") for _ in range(attempts)]
    calls = {"count": 0}

    def timeout(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[index] if index < len(failures) else failures[-1]

    monkeypatch.setattr(requests, "get", timeout)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.get_config("acme", ConfigScope.SYSTEM, "system", "poll_state")

    assert calls["count"] == attempts
    assert exc_info.value.__cause__ is failures[-1]
    assert str(exc_info.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
        operation="document",
    )


def test_get_config_returns_none_on_clean_absence(monkeypatch):
    store = _store_with(_clean_absent_response())
    monkeypatch.setattr(
        requests,
        "get",
        _visit_only(_visit_payload()),
    )
    result = store.get_config("acme", ConfigScope.SYSTEM, "system", "poll_state")
    assert result is None


def test_get_config_returns_entry_on_healthy_hit(monkeypatch):
    store = _store_with(_healthy_hit_response())
    monkeypatch.setattr(
        requests,
        "get",
        _visit_only(_visit_payload(_healthy_fields())),
    )
    entry = store.get_config("acme", ConfigScope.SYSTEM, "system", "poll_state")
    assert isinstance(entry, ConfigEntry)
    assert entry.config_key == "poll_state"
    assert entry.version == 7
    assert entry.config_value == {"last_run": 42}
    assert entry.created_at == datetime(2026, 7, 20, 12, 0, 0, tzinfo=timezone.utc)
    assert entry.updated_at == entry.created_at


def test_get_config_rejects_obsolete_naive_timestamp(monkeypatch):
    fields = _healthy_fields()
    fields["created_at"] = "2026-07-20T12:00:00"

    store = _store_with(_clean_absent_response())
    monkeypatch.setattr(
        requests,
        "get",
        _visit_only(_visit_payload(fields)),
    )
    with pytest.raises(ValueError, match="created_at.*timezone"):
        store.get_config("acme", ConfigScope.SYSTEM, "system", "poll_state")


def test_get_config_history_raises_on_visit_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )

    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.Timeout("visit timed out") for _ in range(attempts)]
    calls = {"count": 0}

    def timeout(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[index] if index < len(failures) else failures[-1]

    monkeypatch.setattr(requests, "get", timeout)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.get_config_history("acme", ConfigScope.SYSTEM, "system", "poll_state")

    assert calls["count"] == attempts
    assert exc_info.value.__cause__ is failures[-1]
    assert str(exc_info.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
    )


def test_list_configs_raises_on_visit_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )

    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.Timeout("visit timed out") for _ in range(attempts)]
    calls = {"count": 0}

    def timeout(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[index] if index < len(failures) else failures[-1]

    monkeypatch.setattr(requests, "get", timeout)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.list_configs("acme")

    assert calls["count"] == attempts
    assert exc_info.value.__cause__ is failures[-1]
    assert str(exc_info.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
    )


class _RecordingVespaApp(_FakeVespaApp):
    """Answers every query with ``response`` and records queries and deletes."""

    def __init__(self, response):
        super().__init__(response)
        self.queries = []
        self.deleted = []

    def query(self, yql=None, **kwargs):
        self.queries.append(yql)
        return self._response

    def delete_data(self, schema, data_id):
        self.deleted.append(data_id)


def test_latest_version_read_is_a_visit_and_asks_no_query(monkeypatch):
    """The latest-version read gates every write. It visits the key's stored
    versions, so it never depends on the search coverage a query reports:
    here every query would answer degraded, and the read never asks one."""
    app = _RecordingVespaApp(_non_ideal_state_response())
    store = VespaConfigStore(vespa_app=app)
    other_key = {**_healthy_fields(), "config_key": "other", "version": 9}
    other_key["config_id"] = "acme:system:system:other"
    rows = [{**_healthy_fields(), "version": version} for version in (5, 7, 6)] + [
        other_key
    ]
    visits = []

    def visit(url, params, timeout):
        visits.append((url, dict(params), timeout))
        return _FakeVisitResponse(
            {"documents": [{"id": "id:config::entry", "fields": f} for f in rows]}
        )

    monkeypatch.setattr(requests, "get", visit)

    latest = store._get_latest_version(
        "acme", ConfigScope.SYSTEM, "system", "poll_state"
    )

    assert latest == 7
    assert app.queries == []
    assert visits == [
        (
            "http://localhost:8080/document/v1/config_metadata/config_metadata/docid/",
            {
                "wantedDocumentCount": 1000,
                "concurrency": 4,
                "selection": 'config_metadata.tenant_id == "acme" and '
                'config_metadata.scope == "system" and '
                'config_metadata.service == "system" and '
                'config_metadata.config_key == "poll_state"',
            },
            30,
        )
    ]


def test_latest_version_read_raises_on_visit_timeout(monkeypatch):
    """A read the store does not answer never reads as "no versions yet",
    which would write version 1 below the real latest: it raises as the
    store being unavailable, so a caller waiting out an outage waits it out."""
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )
    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.Timeout("visit timed out") for _ in range(attempts)]
    calls = {"count": 0}

    def timeout(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[index]

    monkeypatch.setattr(requests, "get", timeout)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as raised:
        store._get_latest_version("acme", ConfigScope.SYSTEM, "system", "poll_state")

    assert calls["count"] == attempts
    assert raised.value.__cause__ is failures[-1]
    assert str(raised.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
    )


@pytest.mark.parametrize(
    "response, coverage",
    [
        (
            _soft_timeout_response,
            "errors=[{'code': 12, 'summary': 'Timeout'}] "
            "coverage={'degraded': {'timeout': True}}",
        ),
        (
            _non_ideal_state_response,
            "errors=[] coverage={'coverage': 97, 'documents': 36, 'degraded': "
            "{'match-phase': False, 'timeout': False, 'adaptive-timeout': False, "
            "'non-ideal-state': True}, 'full': False, 'nodes': 1, 'results': 1, "
            "'resultsFull': 0}",
        ),
    ],
    ids=["soft_timeout", "non_ideal_state"],
)
def test_a_degraded_prune_listing_deletes_nothing(response, coverage, caplog):
    """Pruning is the one write-side step that queries. A listing Vespa
    answers degraded can miss versions, so it raises as the store being
    unavailable; the prune deletes nothing and the next write prunes again."""
    app = _RecordingVespaApp(response())
    store = VespaConfigStore(vespa_app=app)
    config_id = "acme:system:system:poll_state"

    with pytest.raises(ConfigStoreUnavailableError) as raised:
        config_store_module._raise_if_degraded(app.query(), config_id)
    with caplog.at_level("WARNING", logger=config_store_module.logger.name):
        dropped = store._prune_old_versions(config_id, keep=1)

    degraded = (
        "Vespa returned a degraded/soft-timeout response for config "
        f"{config_id}: {coverage}"
    )
    assert str(raised.value) == degraded
    assert type(raised.value.__cause__) is VespaQueryDegraded
    assert dropped == 0
    assert app.deleted == []
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == config_store_module.logger.name
    ] == [f"Could not list versions to prune {config_id!r}: {degraded}"]


def test_get_stats_raises_on_truncated_visit(monkeypatch):
    """A traversal that stops halfway must raise, not present partial (or
    zero) counts as complete stats — a reader keyed off the counts would
    read an empty store during a Vespa blip. Matches the raising sibling
    reads."""
    pages = [
        _FakeVisitResponse(
            {
                "documents": [{"id": "id:config::1", "fields": _healthy_fields()}],
                "continuation": "page-2",
            }
        ),
        requests.HTTPError(response=_missing_response()),
    ]
    calls = {"count": 0}

    def visit(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        page = pages[index]
        if isinstance(page, Exception):
            raise page
        return page

    monkeypatch.setattr(requests, "get", visit)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.get_stats()

    assert calls["count"] == 2
    assert str(exc_info.value) == (
        "Vespa config visit answered HTTP 404 continuing past page 1 "
        "(1 documents read); refusing to return a partial traversal"
    )


def test_get_stats_counts_every_visited_page(monkeypatch):
    """Stats cover every retained version the traversal returns, however
    many pages it takes, not a bounded sample of rows."""

    def fields(tenant_id, scope, config_key, version):
        return {
            **_healthy_fields(),
            "config_id": f"{tenant_id}:{scope}:{scope}:{config_key}",
            "tenant_id": tenant_id,
            "scope": scope,
            "service": scope,
            "config_key": config_key,
            "version": version,
        }

    pages = [
        {
            "documents": [
                {"id": "id:config::1", "fields": fields("acme", "system", "a", 1)},
                {"id": "id:config::2", "fields": fields("acme", "system", "a", 2)},
            ],
            "continuation": "page-2",
        },
        {
            "documents": [
                {"id": "id:config::3", "fields": fields("beta", "routing", "r", 1)},
            ],
        },
    ]
    calls = {"count": 0}

    def visit(*_args, **_kwargs):
        page = pages[calls["count"]]
        calls["count"] += 1
        return _FakeVisitResponse(page)

    monkeypatch.setattr(requests, "get", visit)
    store = _store_with(_clean_absent_response())

    assert store.get_stats() == {
        "total_configs": 2,
        "total_versions": 3,
        "total_tenants": 2,
        "configs_per_scope": {"system": 2, "routing": 1},
        "storage_backend": "vespa",
        "schema_name": store.schema_name,
    }
    assert calls["count"] == 2


def test_export_configs_history_raises_on_truncated_visit(monkeypatch):
    """export_configs(include_history=True) must not return a partial export a
    caller would persist as authoritative when the traversal stops halfway."""
    pages = [
        _FakeVisitResponse(
            {
                "documents": [{"id": "id:config::1", "fields": _healthy_fields()}],
                "continuation": "page-2",
            }
        ),
        requests.HTTPError(response=_missing_response()),
    ]
    calls = {"count": 0}

    def visit(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        page = pages[index]
        if isinstance(page, Exception):
            raise page
        return page

    monkeypatch.setattr(requests, "get", visit)
    store = _store_with(_clean_absent_response())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.export_configs("acme:acme", include_history=True)

    assert calls["count"] == 2
    assert str(exc_info.value) == (
        "Vespa config visit answered HTTP 404 continuing past page 1 "
        "(1 documents read); refusing to return a partial traversal"
    )


class _RaisingVespaApp:
    url = "http://localhost:8080"

    def query(self, yql=None, **kwargs):
        raise ConnectionError("config store unreachable")


def test_get_stats_raises_on_outage(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )

    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.ConnectionError("config store unreachable")] * attempts
    calls = {"count": 0}

    def unreachable(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[min(index, len(failures) - 1)]

    monkeypatch.setattr(requests, "get", unreachable)
    store = VespaConfigStore(vespa_app=_RaisingVespaApp())

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.get_stats()

    assert calls["count"] == attempts
    assert exc_info.value.__cause__ is failures[-1]
    assert str(exc_info.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
    )


def test_export_configs_raises_on_outage(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(
        config_store_module,
        "time",
        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        raising=False,
    )

    attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
    failures = [requests.ConnectionError("config store unreachable")] * attempts
    calls = {"count": 0}

    def unreachable(*_args, **_kwargs):
        index = calls["count"]
        calls["count"] += 1
        raise failures[min(index, len(failures) - 1)]

    monkeypatch.setattr(requests, "get", unreachable)
    store = VespaConfigStore(vespa_app=_FakeVespaApp(_clean_absent_response()))

    with pytest.raises(ConfigStoreUnavailableError) as exc_info:
        store.export_configs("acme:acme", include_history=True)

    assert calls["count"] == attempts
    assert exc_info.value.__cause__ is failures[-1]
    assert str(exc_info.value) == _expected_visit_failure_message(
        attempts,
        sum(
            config_store_module._config_store_visit_backoff_seconds(attempt)
            for attempt in range(1, attempts)
        ),
        failures[-1],
    )
