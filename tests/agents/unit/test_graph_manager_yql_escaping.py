"""Regression tests for tenant_id escaping in GraphManager Vespa queries.

A tenant_id containing a double quote previously produced a malformed
Document-v1 selection (`...tenant_id=="ac"me"`) and a malformed YQL
`contains "ac"me"`, which Vespa rejects — graph traversal then silently
returned [] for that tenant. These tests capture the exact string sent to
the Vespa boundary and assert the quote is escaped via yql_quote.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from cogniverse_agents.graph.graph_manager import GraphManager

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

TENANT = 'ac"me'
SCHEMA = "kg_test"


def _bare_manager(session=None) -> GraphManager:
    """Build a GraphManager without running the model-loading __init__."""
    import requests

    mgr = object.__new__(GraphManager)
    _backend = SimpleNamespace(
        _url="http://vespa",
        _port=8080,
        schema_exists=lambda schema, tenant_id: True,
    )
    mgr._resolve_backend = lambda: _backend
    mgr._tenant_id = TENANT
    mgr._schema_name = SCHEMA
    mgr._http = session if session is not None else requests.Session()
    return mgr


class _FakeResponse:
    ok = True

    @staticmethod
    def json():
        return {"documents": [], "root": {"children": []}}


class _FakeSession:
    """Recorder standing in for the manager's keep-alive requests.Session."""

    def __init__(self, calls):
        self._calls = calls

    def get(self, url, params=None, timeout=None):
        self._calls["url"] = url
        self._calls["params"] = params
        return _FakeResponse()

    def post(self, url, json=None, timeout=None):
        self._calls["url"] = url
        self._calls["json"] = json
        return _FakeResponse()


@pytest.fixture
def captured_get():
    return {}


def test_visit_escapes_tenant_quote(captured_get):
    _bare_manager(_FakeSession(captured_get))._visit(doc_type="node")
    yql = captured_get["json"]["yql"]
    assert yql == (
        f"select * from {SCHEMA} "
        'where doc_type contains "node" and tenant_id contains "ac\\"me"'
    )
    # the malformed (unescaped) form must never reach Vespa
    assert 'tenant_id contains "ac"me"' not in yql


def test_visit_edges_escapes_tenant_and_node_ids(captured_get):
    _bare_manager(_FakeSession(captured_get))._visit_edges(source_node_id='no"de')
    yql = captured_get["json"]["yql"]
    assert 'tenant_id contains "ac\\"me"' in yql
    assert 'source_node_id contains "no\\"de"' in yql
    assert 'tenant_id contains "ac"me"' not in yql


def test_search_nodes_escapes_tenant_quote_in_yql():
    captured = {}

    mgr = _bare_manager(_FakeSession(captured))
    mgr._encoder = MagicMock()
    mgr._encoder.encode.return_value = np.zeros(768)
    mgr.search_nodes("find things")

    yql = captured["json"]["yql"]
    assert 'tenant_id contains "ac\\"me"' in yql
    assert 'tenant_id contains "ac"me"' not in yql
