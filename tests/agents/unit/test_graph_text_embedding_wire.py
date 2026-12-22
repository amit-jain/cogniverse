"""End-to-end round-trip of the KG → text embedder → Vespa write path.

Spins up an HTTP stub that mimics both:
  - the text embedder's ``POST /v1/embeddings`` (one 768-d vector per text)
  - Vespa's Document v1 ``/document/v1/...``, holding no document: a GET is a
    404, a put (POST) or an update (PUT) records its fields

Routes a node upsert through GraphManager and asserts the wire format the
runtime sends: the node's name in the title of the document prompt, and one
``text_embedding`` value list on the node.

Catches the bug where the encoder's output shape and the Document-v1 payload
drift apart silently — the kind of regression that can't be reached by mocking
any single layer in isolation.
"""

from __future__ import annotations

import gzip
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogniverse_agents.graph.graph_manager import GraphManager
from cogniverse_agents.graph.graph_schema import ExtractionResult, Mention, Node
from cogniverse_foundation.config.text_embedding import TextEmbedder

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _StubHandler(BaseHTTPRequestHandler):
    """Two-faced stub: /v1/embeddings for the embedder, /document/v1 for Vespa."""

    embed_requests: list[dict] = []
    feed_payloads: list[tuple[str, dict]] = []  # (path, payload)
    search_requests: list[dict] = []
    refuse: bool = False

    def log_message(self, format, *args):  # silence stderr
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        raw_body = self.rfile.read(length)
        if self.headers.get("content-encoding") == "gzip":
            raw_body = gzip.decompress(raw_body)
        body = json.loads(raw_body)

        if self.path == "/v1/embeddings":
            _StubHandler.embed_requests.append(body)
            rows = [
                {"index": i, "embedding": [3.0, 4.0 * (i % 2)] + [0.0] * 766}
                for i, _ in enumerate(body["input"])
            ]
            payload = json.dumps(
                {"error": "down"} if _StubHandler.refuse else {"data": rows}
            ).encode()
            self.send_response(503 if _StubHandler.refuse else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/search/":
            _StubHandler.search_requests.append(body)
            payload = json.dumps(
                {"root": {"fields": {"totalCount": 0}, "children": []}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path.startswith("/document/v1/"):
            _StubHandler.feed_payloads.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"id": "ok"}')
            return

        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:
        self._reply(404, {"id": self.path})

    def do_PUT(self) -> None:
        raw_body = self.rfile.read(int(self.headers.get("content-length", "0")))
        if self.headers.get("content-encoding") == "gzip":
            raw_body = gzip.decompress(raw_body)
        fields = {
            name: operation["assign"]
            for name, operation in json.loads(raw_body)["fields"].items()
        }
        _StubHandler.feed_payloads.append((self.path, {"fields": fields}))
        self._reply(200, {"id": "ok"})

    def _reply(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def stub():
    _StubHandler.embed_requests = []
    _StubHandler.refuse = False
    _StubHandler.feed_payloads = []
    _StubHandler.search_requests = []
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, _StubHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _make_manager(port: int) -> GraphManager:
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.unified_config import BackendConfig
    from cogniverse_foundation.config.utils import create_default_config_manager
    from cogniverse_vespa.backend import VespaBackend

    backend = VespaBackend(
        backend_config=BackendConfig(
            tenant_id="test_tenant",
            url="http://127.0.0.1",
            port=port,
        ),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        config_manager=create_default_config_manager(),
    )
    return GraphManager(
        backend_resolver=lambda: backend,
        tenant_id="test_tenant",
        schema_name="knowledge_graph_test_tenant",
        embedder=TextEmbedder(
            model="google/embeddinggemma-2",
            service="vllm_omni_embed",
            url=f"http://127.0.0.1:{port}",
        ),
    )


@pytest.fixture
def graph_manager(stub):
    port, capture = stub
    manager = _make_manager(port)
    try:
        yield manager, capture
    finally:
        manager._resolve_backend().close()


def _nodes(*named: tuple[str, str]) -> ExtractionResult:
    anchor = Mention(
        source_doc_id="src1.py",
        segment_id="function:alpha_handler",
        ts_start=0.0,
        ts_end=0.0,
        modality="code",
        evidence_span="def alpha_handler(): ...",
    )
    return ExtractionResult(
        source_doc_id="src1.py",
        nodes=[
            Node(
                tenant_id="test_tenant",
                name=name,
                mentions=[anchor],
                kind="entity",
                description=description,
            )
            for name, description in named
        ],
        edges=[],
    )


def test_node_upsert_writes_one_vector_embedded_behind_the_nodes_name(graph_manager):
    manager, capture = graph_manager

    counts = manager.upsert(
        _nodes(("Alpha", "First node under test"), ("Beta", "Second node"))
    )

    assert counts == {"nodes_upserted": 2, "edges_upserted": 0, "failed_ids": []}
    assert capture.embed_requests == [
        {
            "model": "google/embeddinggemma-2",
            "input": [
                "title: Alpha | text: Alpha\nFirst node under test",
                "title: Beta | text: Beta\nSecond node",
            ],
        }
    ]
    assert len(capture.feed_payloads) == 2
    vectors = {}
    for path, payload in capture.feed_payloads:
        assert "/graph_content/knowledge_graph_test_tenant/docid/" in path
        fields = payload["fields"]
        assert {name for name in fields if "embedding" in name} == {"text_embedding"}
        vectors[fields["name"]] = fields["text_embedding"]
    assert vectors == {
        "Alpha": pytest.approx([1.0] + [0.0] * 767),
        "Beta": pytest.approx([0.6, 0.8] + [0.0] * 766),
    }


def test_nodes_are_embedded_thirty_two_a_request(graph_manager):
    manager, capture = graph_manager

    counts = manager.upsert(
        _nodes(*[(f"Node{i:02d}", f"Number {i}") for i in range(40)])
    )

    assert counts["nodes_upserted"] == 40
    assert [len(request["input"]) for request in capture.embed_requests] == [32, 8]


def test_an_embedder_outage_ships_the_nodes_without_vectors(graph_manager, caplog):
    manager, capture = graph_manager
    capture.refuse = True

    counts = manager.upsert(_nodes(("Alpha", "First node under test")))

    assert counts == {"nodes_upserted": 1, "edges_upserted": 0, "failed_ids": []}
    [(_, payload)] = capture.feed_payloads
    assert payload["fields"]["name"] == "Alpha"
    assert [name for name in payload["fields"] if "embedding" in name] == []
    assert [
        record.levelname
        for record in caplog.records
        if "Text embedding failed for 1 nodes" in record.getMessage()
    ] == ["WARNING"]


def test_query_encoding_sends_the_query_prompt_and_ranks_by_the_vector(graph_manager):
    manager, capture = graph_manager
    existence_checks = []

    def tenant_schema_exists(tenant_id, base_schema_name):
        existence_checks.append((tenant_id, base_schema_name))
        return (tenant_id, base_schema_name) == ("test_tenant", "knowledge_graph")

    manager._resolve_backend().schema_manager = SimpleNamespace(
        tenant_schema_exists=tenant_schema_exists
    )

    results = manager.search_nodes("find me alpha", top_k=5)
    assert results == []
    assert existence_checks == [("test_tenant", "knowledge_graph")]

    assert capture.embed_requests == [
        {
            "model": "google/embeddinggemma-2",
            "input": ["task: search result | query: find me alpha"],
        }
    ]
    [search_request] = capture.search_requests
    vector = search_request.pop("input.query(q)")
    assert vector == pytest.approx([1.0] + [0.0] * 767)
    assert search_request == {
        "yql": (
            "select * from sources knowledge_graph_test_tenant "
            'where tenant_id contains "test_tenant" and doc_type contains "node" '
            "and userQuery() limit 5"
        ),
        "query": "find me alpha",
        "hits": 5,
        "ranking.profile": "hybrid_text_bm25",
        "model.restrict": "knowledge_graph_test_tenant",
    }


def test_a_trace_is_embedded_and_matched_with_the_query(graph_manager):
    manager, capture = graph_manager
    manager._resolve_backend().schema_manager = SimpleNamespace(
        tenant_schema_exists=lambda tenant_id, base_schema_name: True
    )

    manager.search_nodes("discover", trace="radioactivity research")

    assert [request["input"] for request in capture.embed_requests] == [
        ["task: search result | query: discover radioactivity research"]
    ]
    assert [request["query"] for request in capture.search_requests] == [
        "discover radioactivity research"
    ]


def test_concurrent_upserts_keep_each_nodes_own_vector(graph_manager):
    """Eight sources at once through one manager: the vector stored on a node is
    the one the embedder returned for that node's text."""
    manager, capture = graph_manager
    barrier = threading.Barrier(8)

    def upsert(index: int) -> dict:
        barrier.wait(timeout=5)
        return manager.upsert(_nodes((f"A{index}", "first"), (f"B{index}", "second")))

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(upsert, range(8)))

    assert counts == [{"nodes_upserted": 2, "edges_upserted": 0, "failed_ids": []}] * 8
    assert {
        payload["fields"]["name"]: payload["fields"]["text_embedding"][:2]
        for _, payload in capture.feed_payloads
    } == {
        **{f"A{index}": pytest.approx([1.0, 0.0]) for index in range(8)},
        **{f"B{index}": pytest.approx([0.6, 0.8]) for index in range(8)},
    }


def test_edge_upsert_omits_embedding_fields(graph_manager):
    """Edges aren't semantically searchable, so they carry no vector."""
    manager, capture = graph_manager

    from cogniverse_agents.graph.graph_schema import Edge

    result = ExtractionResult(
        source_doc_id="src.py",
        nodes=[],
        edges=[
            Edge(
                tenant_id="test_tenant",
                source="alpha",
                target="beta",
                relation="depends_on",
                evidence_span="from beta import alpha_handler",
                segment_id="function:alpha_handler",
                ts_start=0.0,
                ts_end=0.0,
                modality="code",
                source_doc_id="src.py",
            )
        ],
    )
    counts = manager.upsert(result)
    assert counts == {
        "nodes_upserted": 0,
        "edges_upserted": 1,
        "failed_ids": [],
    }

    assert len(capture.feed_payloads) == 1
    _, payload = capture.feed_payloads[0]
    fields = payload["fields"]
    assert [name for name in fields if "embedding" in name] == []
