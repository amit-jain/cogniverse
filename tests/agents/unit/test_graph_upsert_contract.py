"""Graph upsert surfaces feed failures instead of a silent zero-count success.

A total feed failure (schema missing/unconverged, backend down) returned counts
of zero with no error, so the /graph/upsert route replied HTTP 200 "upserted"
having persisted nothing; and a persistent failure spent the full ~40s
convergence retry budget on every document in the batch. These pin the failed-id
reporting and the batch-level retry cap.
"""

from unittest.mock import MagicMock

import pytest

from cogniverse_agents.graph.graph_manager import GraphManager
from cogniverse_agents.graph.graph_schema import ExtractionResult, Node

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _manager(backend):
    mgr = GraphManager.__new__(GraphManager)
    mgr._resolve_backend = lambda: backend
    mgr._schema_name = "knowledge_graph_acme_acme"
    mgr._tenant_id = "acme:acme"
    # No encoder — nodes ship without embeddings via the encoder-down fallback.
    mgr._encode_documents = lambda texts: [{} for _ in texts]
    return mgr


def _empty_backend():
    """A backend whose graph holds no node yet."""
    backend = MagicMock()
    backend.get_document_fields.return_value = None
    return backend


def _nodes(*names):
    return [
        Node(tenant_id="acme:acme", name=n, description=f"about {n}", mentions=[])
        for n in names
    ]


def test_upsert_reports_failed_ids_and_caps_retry(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    backend = _empty_backend()
    backend.conditional_update_document_fields.side_effect = RuntimeError(
        "... Document type knowledge_graph_acme_acme does not exist"
    )
    mgr = _manager(backend)

    nodes = _nodes("alpha", "beta", "gamma")
    out = mgr.upsert(ExtractionResult(source_doc_id="d1", nodes=nodes, edges=[]))

    # Every feed failed — counts zero AND the failed ids are named.
    assert out["nodes_upserted"] == 0
    assert out["failed_ids"] == [n.doc_id for n in nodes]
    # First node retries the full convergence budget (8 attempts); the rest fail
    # fast (1 attempt each) — 8 + 1 + 1 = 10, not 3 * 8 = 24.
    assert backend.conditional_update_document_fields.call_count == 10


def test_upsert_partial_failure_names_only_the_failed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    nodes = _nodes("alpha", "beta")
    backend = _empty_backend()
    # alpha succeeds, beta fails.
    backend.conditional_update_document_fields.side_effect = [
        True,
        RuntimeError("... does not exist"),
    ]
    mgr = _manager(backend)

    out = mgr.upsert(ExtractionResult(source_doc_id="d1", nodes=nodes, edges=[]))

    assert out["nodes_upserted"] == 1
    assert out["failed_ids"] == [nodes[1].doc_id]


def test_a_node_whose_stored_mentions_cannot_be_read_is_not_written():
    """An unreadable node is a failed id: writing it anyway would drop the
    mentions of every other source."""
    [node] = _nodes("alpha")
    backend = MagicMock()
    backend.get_document_fields.side_effect = RuntimeError("connection refused")

    out = _manager(backend).upsert(
        ExtractionResult(source_doc_id="d1", nodes=[node], edges=[])
    )

    assert out == {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "failed_ids": [node.doc_id],
    }
    assert backend.conditional_update_document_fields.call_args_list == []
    assert backend.put_document_fields.call_args_list == []


def test_a_node_that_never_stops_changing_is_a_failed_id(monkeypatch, caplog):
    monkeypatch.setattr("time.sleep", lambda s: None)
    [node] = _nodes("alpha")
    backend = _empty_backend()
    backend.conditional_update_document_fields.return_value = False

    out = _manager(backend).upsert(
        ExtractionResult(source_doc_id="d1", nodes=[node], edges=[])
    )

    assert out == {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "failed_ids": [node.doc_id],
    }
    assert backend.get_document_fields.call_count == 20
    assert backend.conditional_update_document_fields.call_count == 20
    assert [record.getMessage() for record in caplog.records] == [
        f"Feed for node {node.doc_id} failed: node {node.doc_id} was changed by "
        "another writer on each of 20 attempts"
    ]
