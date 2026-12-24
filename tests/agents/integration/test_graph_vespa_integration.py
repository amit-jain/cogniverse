"""Integration tests for GraphManager against a real Vespa Docker container.

Backed by the project-wide ``shared_memory_vespa`` container; the
``graph_vespa`` fixture co-deploys the tenant-scoped knowledge_graph schema
through the canonical SchemaRegistry pathway and exercises the full
extract → upsert → query round-trip against real embeddings.
"""

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_agents.graph.graph_manager import GraphManager
from cogniverse_agents.graph.graph_schema import (
    Edge,
    ExtractionResult,
    Mention,
    Node,
    normalize_name,
)
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.vespa_test_helpers import answer_partially, schema_full_name


def _test_mention(
    source_doc_id: str = "test.py",
    segment_id: str = "module",
    modality: str = "code",
    evidence_span: str = "test evidence",
) -> Mention:
    return Mention(
        source_doc_id=source_doc_id,
        segment_id=segment_id,
        ts_start=0.0,
        ts_end=0.0,
        modality=modality,
        evidence_span=evidence_span,
    )


TENANT_ID = "test_tenant"
# Must equal the document type the canonical SchemaRegistry pathway actually
# deploys (see deploy_tenant_schema → deploy_schema), which canonicalizes the
# tenant id and so double-suffixes: knowledge_graph_test_tenant_test_tenant.
GRAPH_SCHEMA = schema_full_name("knowledge_graph", TENANT_ID)


def _doc_url(port: int, doc_id: str) -> str:
    return (
        f"http://localhost:{port}/document/v1"
        f"/graph_content/{GRAPH_SCHEMA}/docid/{doc_id}"
    )


def _get_vespa_doc(port: int, doc_id: str, retries: int = 15):
    for _ in range(retries):
        try:
            resp = requests.get(_doc_url(port, doc_id), timeout=5)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        time.sleep(1)
    return None


def _wait_for_config_port(config_port: int, timeout: int = 120) -> bool:
    for _ in range(timeout):
        try:
            resp = requests.get(
                f"http://localhost:{config_port}/ApplicationStatus", timeout=2
            )
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _wait_for_data_port(http_port: int, timeout: int = 120) -> bool:
    for _ in range(timeout):
        try:
            resp = requests.get(
                f"http://localhost:{http_port}/ApplicationStatus", timeout=5
            )
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _wait_for_schema_ready(
    http_port: int, schema_name: str, timeout: int = 120
) -> bool:
    """Feed a minimal probe document to confirm the schema accepts writes."""
    probe = {
        "fields": {
            "doc_id": "readiness_check",
            "tenant_id": "test",
            "doc_type": "node",
            "name": "probe",
            "description": "probe",
            "kind": "concept",
            "mentions": "[]",
            "degree": 0,
            "source_node_id": "",
            "target_node_id": "",
            "relation": "",
            "provenance": "",
            "source_doc_id": "",
            "confidence": 0.0,
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00",
        }
    }
    url = (
        f"http://localhost:{http_port}/document/v1/graph_content/"
        f"{schema_name}/docid/readiness_check"
    )
    for i in range(timeout):
        try:
            resp = requests.post(url, json=probe, timeout=5)
            if resp.status_code in (200, 201):
                requests.delete(url, timeout=5)
                return True
            if i % 10 == 0:
                print(
                    f"   readiness attempt {i + 1}: {resp.status_code} {resp.text[:100]}"
                )
        except Exception as exc:
            if i % 10 == 0:
                print(f"   readiness attempt {i + 1}: {exc}")
        time.sleep(1)
    return False


@pytest.fixture(scope="module")
def graph_vespa(shared_memory_vespa):
    """Module-scoped graph-schema fixture backed by the project-wide
    ``shared_vespa`` (re-exported via shared_memory_vespa).

    Deploys ``knowledge_graph_test_tenant`` via SchemaRegistry —
    merge-safe alongside the other tenant schemas already on
    shared_vespa. Yields the same ``{http_port, config_port}`` shape
    consumers expect.
    """
    from tests.utils.vespa_test_helpers import deploy_tenant_schema

    deploy_tenant_schema(
        shared_memory_vespa,
        tenant_id=TENANT_ID,
        base_schema_name="knowledge_graph",
        config_manager=shared_memory_vespa["config_manager"],
    )

    http_port = shared_memory_vespa["http_port"]

    if not _wait_for_schema_ready(http_port, GRAPH_SCHEMA, timeout=120):
        pytest.fail(f"Schema {GRAPH_SCHEMA} not ready within 120s")

    yield {
        "http_port": http_port,
        "config_port": shared_memory_vespa["config_port"],
    }
    # No teardown — shared_vespa owns the container; the deployed
    # knowledge_graph_test_tenant schema stays around until session end.


@pytest.fixture(scope="module")
def graph_backend_resolver(graph_vespa):
    """The tenant's production VespaBackend on the test Vespa, resolved
    through BackendRegistry per call."""
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import SystemConfig
    from cogniverse_vespa.config.config_store import VespaConfigStore

    http_port = graph_vespa["http_port"]
    config_port = graph_vespa["config_port"]

    BackendRegistry._backend_instances.clear()
    config_store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=http_port,
    )
    config_manager = ConfigManager(store=config_store)
    config_manager.set_system_config(
        SystemConfig(backend_url="http://localhost", backend_port=http_port)
    )
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))

    def resolve_backend():
        return BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id=TENANT_ID,
            config={
                "backend": {
                    "url": "http://localhost",
                    "config_port": config_port,
                    "port": http_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

    try:
        yield resolve_backend
    finally:
        BackendRegistry._backend_instances.clear()


@pytest.fixture(scope="module")
def graph_manager(graph_vespa, graph_backend_resolver, served_text_embedder):
    """GraphManager wired to the test Vespa via the production VespaBackend
    (BackendRegistry path) and the real PyLate /pooling server."""
    manager = GraphManager(
        backend_resolver=graph_backend_resolver,
        tenant_id=TENANT_ID,
        schema_name=GRAPH_SCHEMA,
        embedder=served_text_embedder,
    )
    yield manager, graph_vespa["http_port"]


@pytest.mark.integration
class TestGraphVespaUpsert:
    """Upsert nodes/edges and verify they're retrievable from real Vespa."""

    def test_upsert_nodes_persists_to_vespa(self, graph_manager):
        manager, port = graph_manager

        result = ExtractionResult(
            source_doc_id="test_upsert.py",
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="IntegrationAlpha",
                    kind="entity",
                    description="First integration node",
                    mentions=[_test_mention(source_doc_id="test_upsert.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="IntegrationBeta",
                    kind="entity",
                    description="Second integration node",
                    mentions=[_test_mention(source_doc_id="test_upsert.py")],
                ),
            ],
            edges=[],
        )
        counts = manager.upsert(result)
        assert counts["nodes_upserted"] == 2

        doc_id_alpha = "kg_node_test_tenant_integrationalpha"
        doc = _get_vespa_doc(port, doc_id_alpha)
        assert doc is not None, f"Node {doc_id_alpha} not in Vespa after upsert"
        fields = doc.get("fields", {})
        assert fields.get("doc_type") == "node"
        assert fields.get("tenant_id") == TENANT_ID
        assert fields.get("name") == "IntegrationAlpha"
        assert fields.get("kind") == "entity"
        assert fields.get("description") == "First integration node"

    def test_upsert_edges_persists_to_vespa(self, graph_manager):
        manager, port = graph_manager

        result = ExtractionResult(
            source_doc_id="test_edges.py",
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="EdgeSource",
                    kind="entity",
                    mentions=[_test_mention(source_doc_id="test_edges.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="EdgeTarget",
                    kind="entity",
                    mentions=[_test_mention(source_doc_id="test_edges.py")],
                ),
            ],
            edges=[
                Edge(
                    tenant_id=TENANT_ID,
                    source="EdgeSource",
                    target="EdgeTarget",
                    relation="calls",
                    evidence_span="EdgeSource calls EdgeTarget()",
                    segment_id="function:test",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    provenance="EXTRACTED",
                    source_doc_id="test_edges.py",
                ),
            ],
        )
        counts = manager.upsert(result)
        assert counts["edges_upserted"] == 1

        edges = manager._visit_edges(source_node_id="edgesource")
        assert len(edges) == 1
        edge = edges[0]
        assert edge.get("relation") == "calls"
        assert edge.get("provenance") == "EXTRACTED"
        assert edge.get("target_node_id") == "edgetarget"

    @staticmethod
    def _shared_node(source: str, evidence: str) -> ExtractionResult:
        return ExtractionResult(
            source_doc_id=source,
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="Shared Kitchen Window",
                    description=f"named by {source}",
                    mentions=[
                        _test_mention(
                            source_doc_id=source,
                            segment_id="seg_0",
                            modality="document",
                            evidence_span=evidence,
                        )
                    ],
                )
            ],
        )

    @staticmethod
    def _stored_mentions(port: int) -> list:
        url = _doc_url(port, f"kg_node_{TENANT_ID}_shared_kitchen_window")
        response = requests.get(url, timeout=10)
        assert response.status_code == 200, response.text
        return [
            (mention["source_doc_id"], mention["evidence_span"])
            for mention in json.loads(response.json()["fields"]["mentions"])
        ]

    def test_a_node_keeps_the_mentions_of_every_source_naming_it(self, graph_manager):
        """A second source naming a stored entity adds its mention; a source
        indexed again replaces its own and no other's."""
        manager, port = graph_manager
        url = _doc_url(port, f"kg_node_{TENANT_ID}_shared_kitchen_window")
        requests.delete(url, timeout=10).raise_for_status()
        persisted = {"nodes_upserted": 1, "edges_upserted": 0, "failed_ids": []}

        assert manager.upsert(self._shared_node("a.txt", "a window")) == persisted
        assert manager.upsert(self._shared_node("b.txt", "the window")) == persisted
        assert self._stored_mentions(port) == [
            ("a.txt", "a window"),
            ("b.txt", "the window"),
        ]

        assert manager.upsert(self._shared_node("a.txt", "one window")) == persisted
        assert self._stored_mentions(port) == [
            ("b.txt", "the window"),
            ("a.txt", "one window"),
        ]
        stored = requests.get(url, timeout=10).json()["fields"]
        assert (stored["name"], stored["description"]) == (
            "Shared Kitchen Window",
            "named by a.txt",
        )
        assert len(stored["text_embedding"]["values"]) == 768

    @pytest.mark.parametrize("stored_before", [False, True])
    def test_concurrent_sources_naming_one_entity_each_keep_their_mention(
        self, graph_manager, stored_before, monkeypatch
    ):
        """Eight sources write the node together, every one having read it
        before any wrote."""
        manager, port = graph_manager
        url = _doc_url(port, f"kg_node_{TENANT_ID}_shared_kitchen_window")
        requests.delete(url, timeout=10).raise_for_status()
        first = [("first.txt", "a window")] if stored_before else []
        for source, evidence in first:
            manager.upsert(self._shared_node(source, evidence))

        backend_type = type(manager.backend_resolver())
        read = backend_type.get_document_fields
        together = threading.Barrier(8)
        waited = threading.local()

        def read_together(self, *args, **kwargs):
            fields = read(self, *args, **kwargs)
            if not getattr(waited, "done", False):
                waited.done = True
                together.wait(timeout=60)
            return fields

        monkeypatch.setattr(backend_type, "get_document_fields", read_together)
        sources = [(f"s{index}.txt", f"window {index}") for index in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda source: manager.upsert(self._shared_node(*source)), sources
                )
            )

        assert (
            results
            == [{"nodes_upserted": 1, "edges_upserted": 0, "failed_ids": []}] * 8
        )
        assert sorted(self._stored_mentions(port)) == sorted(first + sources)

    def test_upsert_merges_duplicate_nodes(self, graph_manager):
        """Two nodes with the same normalized name get merged into one document
        whose mentions are the union of both inputs.
        """
        manager, port = graph_manager

        result = ExtractionResult(
            source_doc_id="first.py",
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="MergeMe",
                    mentions=[
                        _test_mention(source_doc_id="first.py", segment_id="module")
                    ],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="mergeme",
                    mentions=[
                        _test_mention(source_doc_id="second.py", segment_id="module")
                    ],
                ),
            ],
            edges=[],
        )
        counts = manager.upsert(result)
        assert counts["nodes_upserted"] == 1

        doc = _get_vespa_doc(port, "kg_node_test_tenant_mergeme")
        assert doc is not None
        mentions_json = doc.get("fields", {}).get("mentions", "[]")
        mentions = json.loads(mentions_json)
        source_doc_ids = {m["source_doc_id"] for m in mentions}
        assert source_doc_ids == {"first.py", "second.py"}


@pytest.mark.integration
class TestGraphVespaQueries:
    """Test neighbors/path/stats against real Vespa."""

    def test_neighbors_returns_outgoing_and_incoming(self, graph_manager):
        manager, _ = graph_manager

        result = ExtractionResult(
            source_doc_id="neighbors_test.py",
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="NeighborHub",
                    mentions=[_test_mention(source_doc_id="neighbors_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="NeighborOut1",
                    mentions=[_test_mention(source_doc_id="neighbors_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="NeighborOut2",
                    mentions=[_test_mention(source_doc_id="neighbors_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="NeighborIn1",
                    mentions=[_test_mention(source_doc_id="neighbors_test.py")],
                ),
            ],
            edges=[
                Edge(
                    tenant_id=TENANT_ID,
                    source="NeighborHub",
                    target="NeighborOut1",
                    relation="calls",
                    evidence_span="NeighborHub calls NeighborOut1",
                    segment_id="function:NeighborHub",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="neighbors_test.py",
                ),
                Edge(
                    tenant_id=TENANT_ID,
                    source="NeighborHub",
                    target="NeighborOut2",
                    relation="imports",
                    evidence_span="NeighborHub imports NeighborOut2",
                    segment_id="function:NeighborHub",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="neighbors_test.py",
                ),
                Edge(
                    tenant_id=TENANT_ID,
                    source="NeighborIn1",
                    target="NeighborHub",
                    relation="calls",
                    evidence_span="NeighborIn1 calls NeighborHub",
                    segment_id="function:NeighborIn1",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="neighbors_test.py",
                ),
            ],
        )
        manager.upsert(result)
        time.sleep(2)

        neighbors = manager.get_neighbors("NeighborHub")
        assert neighbors["node_id"] == "neighborhub"

        out_targets = {e["target_node_id"] for e in neighbors["out_edges"]}
        assert out_targets == {"neighborout1", "neighborout2"}

        in_sources = {e["source_node_id"] for e in neighbors["in_edges"]}
        assert in_sources == {"neighborin1"}

    def test_path_finds_route(self, graph_manager):
        manager, _ = graph_manager

        result = ExtractionResult(
            source_doc_id="path_test.py",
            nodes=[
                Node(
                    tenant_id=TENANT_ID,
                    name="PathA",
                    mentions=[_test_mention(source_doc_id="path_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="PathB",
                    mentions=[_test_mention(source_doc_id="path_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="PathC",
                    mentions=[_test_mention(source_doc_id="path_test.py")],
                ),
                Node(
                    tenant_id=TENANT_ID,
                    name="PathD",
                    mentions=[_test_mention(source_doc_id="path_test.py")],
                ),
            ],
            edges=[
                Edge(
                    tenant_id=TENANT_ID,
                    source="PathA",
                    target="PathB",
                    relation="calls",
                    evidence_span="PathA calls PathB",
                    segment_id="function:PathA",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="path_test.py",
                ),
                Edge(
                    tenant_id=TENANT_ID,
                    source="PathB",
                    target="PathC",
                    relation="calls",
                    evidence_span="PathB calls PathC",
                    segment_id="function:PathB",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="path_test.py",
                ),
                Edge(
                    tenant_id=TENANT_ID,
                    source="PathC",
                    target="PathD",
                    relation="calls",
                    evidence_span="PathC calls PathD",
                    segment_id="function:PathC",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="path_test.py",
                ),
            ],
        )
        manager.upsert(result)
        time.sleep(2)

        path = manager.get_path("PathA", "PathD", max_depth=5)
        assert path == ["patha", "pathb", "pathc", "pathd"]

    def test_path_visits_frontier_concurrently(self, graph_manager, monkeypatch):
        manager, _ = graph_manager

        fanout = ["CcA1", "CcA2", "CcA3", "CcA4"]
        nodes = [
            Node(
                tenant_id=TENANT_ID,
                name=name,
                mentions=[_test_mention(source_doc_id="concur_test.py")],
            )
            for name in ["CcSource", *fanout, "CcTarget"]
        ]
        edges = []
        for fan in fanout:
            edges.append(
                Edge(
                    tenant_id=TENANT_ID,
                    source="CcSource",
                    target=fan,
                    relation="calls",
                    evidence_span=f"CcSource calls {fan}",
                    segment_id="function:CcSource",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="concur_test.py",
                )
            )
            edges.append(
                Edge(
                    tenant_id=TENANT_ID,
                    source=fan,
                    target="CcTarget",
                    relation="calls",
                    evidence_span=f"{fan} calls CcTarget",
                    segment_id=f"function:{fan}",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="code",
                    source_doc_id="concur_test.py",
                )
            )
        manager.upsert(
            ExtractionResult(source_doc_id="concur_test.py", nodes=nodes, edges=edges)
        )
        time.sleep(2)

        fanout_ids = {normalize_name(name) for name in fanout}
        barrier = threading.Barrier(len(fanout), timeout=20)
        real_visit_edges = manager._visit_edges

        def barrier_gated(source_node_id=None, target_node_id=None):
            # CcSource fans out to four nodes that share one BFS level. A serial
            # implementation visits them one at a time, so the barrier never
            # fills — the first caller blocks until the 20s timeout raises
            # BrokenBarrierError and the test fails. Only concurrent fetching
            # gets all four into the barrier at once.
            if source_node_id in fanout_ids:
                barrier.wait()
            return real_visit_edges(
                source_node_id=source_node_id, target_node_id=target_node_id
            )

        monkeypatch.setattr(manager, "_visit_edges", barrier_gated)

        path = manager.get_path("CcSource", "CcTarget", max_depth=5)
        assert path is not None
        assert path[0] == "ccsource"
        assert path[-1] == "cctarget"
        assert len(path) == 3
        assert path[1] in fanout_ids

    def test_stats_reports_counts_and_top_nodes(self, graph_manager):
        manager, _ = graph_manager
        time.sleep(2)

        stats = manager.get_stats()
        assert stats["node_count"] >= 4
        assert stats["edge_count"] >= 3
        top = stats["top_nodes"]
        assert isinstance(top, list)
        assert len(top) > 0
        assert all("node_id" in entry and "degree" in entry for entry in top)


@pytest.mark.integration
class TestGraphExtractorE2E:
    """Extract from real files → upsert → query round-trip."""

    def test_code_extractor_roundtrip(self, graph_manager):
        manager, port = graph_manager

        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "roundtrip.py"
            f.write_text(
                "def alpha():\n"
                "    beta()\n"
                "\n"
                "def beta():\n"
                "    return 42\n"
                "\n"
                "class Runner:\n"
                "    def run(self):\n"
                "        alpha()\n"
            )

            result = manager.extract_file(f, source_doc_id="roundtrip.py")

        assert result is not None
        counts = manager.upsert(result)
        assert counts["nodes_upserted"] >= 3

        alpha_doc = _get_vespa_doc(port, "kg_node_test_tenant_alpha")
        assert alpha_doc is not None
        assert alpha_doc.get("fields", {}).get("kind") == "entity"

        time.sleep(2)
        neighbors = manager.get_neighbors("roundtrip")
        out_targets = {e["target_node_id"] for e in neighbors["out_edges"]}
        assert "alpha" in out_targets or "beta" in out_targets


@pytest.fixture
def graph_query_backend(graph_vespa, shared_memory_vespa):
    from cogniverse_core.factories.backend_factory import BackendFactory
    from cogniverse_foundation.config.unified_config import BackendConfig
    from cogniverse_vespa.backend import VespaBackend

    backend = BackendFactory.create_backend_with_dependencies(
        backend_class=VespaBackend,
        backend_config=BackendConfig(
            backend_type="vespa",
            url="http://localhost",
            port=graph_vespa["http_port"],
            tenant_id=TENANT_ID,
        ),
        config_manager=shared_memory_vespa["config_manager"],
        schema_loader=shared_memory_vespa["schema_loader"],
        backend_init_config={"config_port": graph_vespa["config_port"]},
    )
    try:
        yield backend
    finally:
        backend.close()


_UNIT_VECTOR = [1.0] + [0.0] * 767


class _FixedEncoder:
    """One fixed vector per text, a single vector for a single string."""

    def encode(self, texts, is_query=False, titles=None):
        if isinstance(texts, str):
            return np.asarray(_UNIT_VECTOR, dtype=np.float32)
        return np.asarray([_UNIT_VECTOR] * len(texts), dtype=np.float32)


@pytest.mark.integration
class TestSearchNodesRealVespa:
    """search_nodes runs its real /search/ vector+bm25 query and returns the
    node, rather than silently falling back to the substring _visit."""

    def _feed_node(self, port, doc_id, name, description):
        fields = {
            "doc_id": doc_id,
            "tenant_id": TENANT_ID,
            "doc_type": "node",
            "name": name,
            "description": description,
            "text_embedding": _UNIT_VECTOR,
        }
        r = requests.post(_doc_url(port, doc_id), json={"fields": fields}, timeout=15)
        assert r.status_code in (200, 201), r.text[:300]

    def test_search_nodes_uses_real_query_not_substring_fallback(
        self, graph_vespa, graph_query_backend, monkeypatch
    ):
        port = graph_vespa["http_port"]
        self._feed_node(
            port,
            "kg_node_search_marie",
            "Marie Curie",
            "studied radioactivity and polonium isotopes",
        )
        self._feed_node(
            port,
            "kg_node_search_other",
            "Random Topic",
            "unrelated cooking recipes and gardening",
        )
        time.sleep(2)

        mgr = GraphManager.__new__(GraphManager)
        mgr._schema_name = GRAPH_SCHEMA
        mgr._tenant_id = TENANT_ID
        mgr._resolve_backend = lambda: graph_query_backend
        # __new__ skips __init__; the /search/ query path needs the session.
        mgr._http = requests.Session()

        # A fixed query vector: the encoder is exercised elsewhere; here we
        # cover the Vespa query path.
        mgr._encoder = _FixedEncoder()

        # The fallback only does substring name matching; "radioactivity" is in
        # the description, not the name, so a fallback would miss it. Asserting
        # no fallback fired proves the real /search/ query (not _visit) returned
        # the hit.
        visit_calls = []
        real_visit = mgr._visit

        def _spy_visit(*args, **kwargs):
            visit_calls.append((args, kwargs))
            return real_visit(*args, **kwargs)

        monkeypatch.setattr(mgr, "_visit", _spy_visit)

        results = mgr.search_nodes("radioactivity polonium", top_k=10)

        assert visit_calls == [], (
            "search_nodes fell back to substring _visit instead of running the "
            "real /search/ query"
        )
        names = [r.get("name") for r in results]
        assert names == ["Marie Curie"]

    def test_search_nodes_survives_conflicting_query_tensor_schema(
        self, graph_vespa, shared_memory_vespa, graph_query_backend, monkeypatch
    ):
        """Rank inputs are read from the graph schema, not from the video chunk
        schema that ranks with other inputs."""
        from tests.utils.vespa_test_helpers import deploy_tenant_schema

        deploy_tenant_schema(
            shared_memory_vespa,
            tenant_id=TENANT_ID,
            base_schema_name="video_embeddinggemma2_sv_chunk_6s",
            config_manager=shared_memory_vespa["config_manager"],
        )
        port = graph_vespa["http_port"]
        conflicting = schema_full_name("video_embeddinggemma2_sv_chunk_6s", TENANT_ID)
        # The graph probe document doesn't fit the video chunk schema, so
        # poll doc-type liveness via GET: 404 = type known + doc absent.
        probe_url = (
            f"http://localhost:{port}/document/v1/graph_content/"
            f"{conflicting}/docid/liveness_probe"
        )
        for _ in range(120):
            if requests.get(probe_url, timeout=5).status_code in (200, 404):
                break
            time.sleep(1)
        else:
            pytest.fail(f"conflicting schema {conflicting} doc type never went live")
        if not _wait_for_schema_ready(port, GRAPH_SCHEMA, timeout=120):
            pytest.fail(f"Schema {GRAPH_SCHEMA} not ready after co-deploy")

        self._feed_node(
            port,
            "kg_node_search_ada",
            "Ada Lovelace",
            "wrote the first analytical engine program",
        )
        time.sleep(2)

        mgr = GraphManager.__new__(GraphManager)
        mgr._schema_name = GRAPH_SCHEMA
        mgr._tenant_id = TENANT_ID
        mgr._resolve_backend = lambda: graph_query_backend
        # __new__ skips __init__; the /search/ query path needs the session.
        mgr._http = requests.Session()
        mgr._encoder = _FixedEncoder()

        visit_calls = []
        real_visit = mgr._visit

        def _spy_visit(*args, **kwargs):
            visit_calls.append((args, kwargs))
            return real_visit(*args, **kwargs)

        monkeypatch.setattr(mgr, "_visit", _spy_visit)

        results = mgr.search_nodes("analytical engine program", top_k=10)

        assert visit_calls == [], (
            "search_nodes fell back to _visit — the video chunk schema's query "
            "inputs leaked into the graph query (model.restrict missing)"
        )
        names = [r.get("name") for r in results]
        assert names == ["Ada Lovelace"]


def _unserved_embedder():
    """The deployment's text model at an endpoint nothing listens on."""
    from cogniverse_foundation.config.text_embedding import (
        DEFAULT_TEXT_EMBEDDING_MODEL,
        TextEmbedder,
        embedding_service_spec,
    )

    return TextEmbedder(
        model=DEFAULT_TEXT_EMBEDDING_MODEL,
        service=embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name,
        url="http://127.0.0.1:1",
    )


@pytest.fixture(scope="module")
def graph_store(graph_vespa, graph_backend_resolver):
    """GraphManager on the test Vespa whose nodes carry a fixed vector: the
    encoder is exercised by the upsert tests, these cover the stored graph."""
    manager = GraphManager(
        backend_resolver=graph_backend_resolver,
        tenant_id=TENANT_ID,
        schema_name=GRAPH_SCHEMA,
        embedder=_unserved_embedder(),
    )
    manager._encoder = _FixedEncoder()
    return manager, graph_vespa["http_port"]


def _named_by(source: str, *names: str) -> ExtractionResult:
    """``source`` naming each of ``names`` once."""
    return ExtractionResult(
        source_doc_id=source,
        nodes=[
            Node(
                tenant_id=TENANT_ID,
                name=name,
                kind="entity",
                label="Person",
                description=f"{name} as described",
                mentions=[
                    _test_mention(
                        source_doc_id=source,
                        segment_id=f"{source}_seg_0",
                        modality="document",
                        evidence_span=f"{source} names {name}",
                    )
                ],
            )
            for name in names
        ],
    )


def _node_url(port: int, name: str) -> str:
    return _doc_url(port, f"kg_node_{TENANT_ID}_{normalize_name(name)}")


def _stored_node(port: int, name: str):
    """The node's stored fields, or None when Vespa holds no such node."""
    response = requests.get(_node_url(port, name), timeout=10)
    if response.status_code == 404:
        return None
    assert response.status_code == 200, response.text
    return response.json()["fields"]


def _mention_sources(port: int, name: str) -> list:
    return [
        mention["source_doc_id"]
        for mention in json.loads(_stored_node(port, name)["mentions"])
    ]


_UPSERTED = {"edges_upserted": 0, "failed_ids": []}


@pytest.mark.integration
class TestGraphVespaSourceDelete:
    """``delete_mentions_of`` against the stored graph: a deleted source
    leaves no mention behind and no node that only it named."""

    def test_a_deleted_source_leaves_no_mention_and_no_node_only_it_named(
        self, graph_store
    ):
        manager, port = graph_store
        tag = os.urandom(6).hex()
        gone, kept = f"gone{tag}", f"kept{tag}"
        # Shares the deleted id as a prefix; its mention text quotes that id.
        longer = f"{gone}ff"
        shared, only_gone, only_kept, quoting = (
            f"Shared Harbour {tag}",
            f"Gone Pier {tag}",
            f"Kept Pier {tag}",
            f"Quoting Pier {tag}",
        )

        assert manager.upsert(_named_by(gone, shared, only_gone)) == {
            "nodes_upserted": 2,
            **_UPSERTED,
        }
        assert manager.upsert(_named_by(kept, shared, only_kept)) == {
            "nodes_upserted": 2,
            **_UPSERTED,
        }
        assert manager.upsert(_named_by(longer, quoting)) == {
            "nodes_upserted": 1,
            **_UPSERTED,
        }
        before = {
            name: _stored_node(port, name) for name in (shared, only_kept, quoting)
        }
        assert _mention_sources(port, shared) == [gone, kept]

        assert manager.delete_mentions_of(gone) == {
            "mentions_removed": 2,
            "nodes_deleted": 1,
        }

        after = _stored_node(port, shared)
        assert json.loads(after["mentions"]) == [
            {
                "source_doc_id": kept,
                "segment_id": f"{kept}_seg_0",
                "ts_start": 0.0,
                "ts_end": 0.0,
                "modality": "document",
                "evidence_span": f"{kept} names {shared}",
            }
        ]
        unchanged = set(after) - {"mentions", "updated_at"}
        assert {key: after[key] for key in unchanged} == {
            key: before[shared][key] for key in unchanged
        }
        assert sorted(unchanged) == [
            "created_at",
            "degree",
            "description",
            "doc_id",
            "doc_type",
            "kind",
            "label",
            "name",
            "tenant_id",
            "text_embedding",
        ]
        assert after["updated_at"] != before[shared]["updated_at"]
        assert _stored_node(port, only_gone) is None
        assert _stored_node(port, only_kept) == before[only_kept]
        assert _stored_node(port, quoting) == before[quoting]

        assert manager.delete_mentions_of(gone) == {
            "mentions_removed": 0,
            "nodes_deleted": 0,
        }
        with pytest.raises(ValueError, match="requires a source_doc_id"):
            manager.delete_mentions_of("")

    @pytest.mark.parametrize("another_source_stays", [True, False])
    def test_concurrent_deletes_of_sources_sharing_a_node_each_take_their_own(
        self, graph_store, another_source_stays, monkeypatch
    ):
        """Eight sources are deleted together, every delete having read the
        shared node before any wrote it."""
        manager, port = graph_store
        tag = os.urandom(6).hex()
        shared = f"Crowded Quay {tag}"
        leaving = [f"leaving{index}{tag}" for index in range(8)]
        staying = [f"staying{tag}"] if another_source_stays else []
        for source in leaving + staying:
            manager.upsert(_named_by(source, shared))
        assert _mention_sources(port, shared) == leaving + staying

        backend_type = type(manager.backend_resolver())
        read = backend_type.get_document_fields
        together = threading.Barrier(8)
        waited = threading.local()

        def read_together(self, *args, **kwargs):
            fields = read(self, *args, **kwargs)
            if not getattr(waited, "done", False):
                waited.done = True
                together.wait(timeout=60)
            return fields

        monkeypatch.setattr(backend_type, "get_document_fields", read_together)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(manager.delete_mentions_of, leaving))

        assert [result["mentions_removed"] for result in results] == [1] * 8
        if another_source_stays:
            assert [result["nodes_deleted"] for result in results] == [0] * 8
            assert _mention_sources(port, shared) == staying
        else:
            assert sorted(result["nodes_deleted"] for result in results) == [0] * 7 + [
                1
            ]
            assert _stored_node(port, shared) is None

    def test_an_upsert_that_read_a_node_since_deleted_does_not_restore_its_mentions(
        self, graph_store, monkeypatch
    ):
        """The node's only source is deleted between another source's read of
        the node and its write."""
        manager, port = graph_store
        tag = os.urandom(6).hex()
        gone, arriving = f"gone{tag}", f"arriving{tag}"
        shared = f"Tidal Lock {tag}"
        manager.upsert(_named_by(gone, shared))

        backend_type = type(manager.backend_resolver())
        read = backend_type.get_document_fields
        deleted = []

        def read_then_delete(self, *args, **kwargs):
            fields = read(self, *args, **kwargs)
            if not deleted:
                deleted.append(None)
                deleted[0] = manager.delete_mentions_of(gone)
            return fields

        monkeypatch.setattr(backend_type, "get_document_fields", read_then_delete)
        upserted = manager.upsert(_named_by(arriving, shared))

        assert deleted == [{"mentions_removed": 1, "nodes_deleted": 1}]
        assert upserted == {"nodes_upserted": 1, **_UPSERTED}
        assert _mention_sources(port, shared) == [arriving]

    def test_a_write_failing_midway_raises_and_a_repeat_removes_the_rest(
        self, graph_store, monkeypatch
    ):
        manager, port = graph_store
        tag = os.urandom(6).hex()
        gone, kept = f"gone{tag}", f"kept{tag}"
        names = [f"Breakwater {index} {tag}" for index in range(3)]
        manager.upsert(_named_by(gone, *names))
        manager.upsert(_named_by(kept, *names))

        backend_type = type(manager.backend_resolver())
        write = backend_type.conditional_update_document_fields
        writes = []

        def second_write_fails(self, document_id, *args, **kwargs):
            writes.append(document_id)
            if len(writes) == 2:
                raise ConnectionError("vespa went away")
            return write(self, document_id, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(
                backend_type, "conditional_update_document_fields", second_write_fails
            )
            with pytest.raises(RuntimeError) as failure:
                manager.delete_mentions_of(gone)

        assert str(failure.value) == (
            f"Removing the mentions of source {gone!r} stopped at node "
            f"{writes[1]} with 1 mentions removed and 0 nodes deleted: "
            "vespa went away"
        )
        assert isinstance(failure.value.__cause__, ConnectionError)
        assert sorted(_mention_sources(port, name) for name in names) == [
            [gone, kept],
            [gone, kept],
            [kept],
        ]

        assert manager.delete_mentions_of(gone) == {
            "mentions_removed": 2,
            "nodes_deleted": 0,
        }
        assert [_mention_sources(port, name) for name in names] == [[kept]] * 3

    def test_an_unreachable_backend_raises_instead_of_reporting_nothing_to_remove(
        self, graph_store, shared_memory_vespa
    ):
        from cogniverse_core.factories.backend_factory import BackendFactory
        from cogniverse_foundation.config.unified_config import BackendConfig
        from cogniverse_vespa.backend import VespaBackend

        manager, port = graph_store
        tag = os.urandom(6).hex()
        gone, shared = f"gone{tag}", f"Dark Mole {tag}"
        manager.upsert(_named_by(gone, shared))

        dead_port = 9
        unreachable = BackendFactory.create_backend_with_dependencies(
            backend_class=VespaBackend,
            backend_config=BackendConfig(
                backend_type="vespa",
                url="http://localhost",
                port=dead_port,
                tenant_id=TENANT_ID,
            ),
            config_manager=shared_memory_vespa["config_manager"],
            schema_loader=shared_memory_vespa["schema_loader"],
            backend_init_config={"config_port": shared_memory_vespa["config_port"]},
        )
        cut_off = GraphManager(
            backend_resolver=lambda: unreachable,
            tenant_id=TENANT_ID,
            schema_name=GRAPH_SCHEMA,
            embedder=_unserved_embedder(),
        )
        try:
            with pytest.raises(RuntimeError) as failure:
                cut_off.delete_mentions_of(gone)
        finally:
            unreachable.close()

        assert f"localhost:{dead_port}/document/v1/graph_content/{GRAPH_SCHEMA}" in str(
            failure.value
        )
        assert _mention_sources(port, shared) == [gone]

    @pytest.mark.parametrize("missing", [1, 3])
    def test_edges_a_partial_answer_leaves_out_raise_and_a_repeat_deletes_them(
        self, graph_store, shared_memory_vespa, missing
    ):
        """Vespa answers from half its documents; ``missing`` of the source's
        three edges are in the other half."""
        from cogniverse_agents.search.vespa_query import VespaSearchDegraded
        from cogniverse_core.factories.backend_factory import BackendFactory
        from cogniverse_foundation.config.unified_config import BackendConfig
        from cogniverse_vespa.backend import VespaBackend

        manager, port = graph_store
        tag = os.urandom(6).hex()
        gone, kept = f"gone{tag}", f"kept{tag}"
        hub = f"Lock Keeper {tag}"

        def edges_of(source: str, count: int) -> list:
            return [
                Edge(
                    tenant_id=TENANT_ID,
                    source=hub,
                    target=f"Sluice {source} {index}",
                    relation="opens",
                    evidence_span="the keeper opens the sluice",
                    segment_id=f"{source}_seg_{index}",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality="document",
                    source_doc_id=source,
                )
                for index in range(count)
            ]

        gone_edges, kept_edges = edges_of(gone, 3), edges_of(kept, 2)
        for source, edges in ((gone, gone_edges), (kept, kept_edges)):
            assert manager.upsert(
                ExtractionResult(source_doc_id=source, edges=edges)
            ) == {
                "nodes_upserted": 0,
                "edges_upserted": len(edges),
                "failed_ids": [],
            }
        unseen = {edge.doc_id for edge in gone_edges[:missing]}

        def stored(edges: list) -> list:
            return [
                requests.get(_doc_url(port, edge.doc_id), timeout=10).status_code
                for edge in edges
            ]

        upstream = f"http://localhost:{port}"

        def partial(method, path, body):
            if (method, path) != ("POST", "/search/"):
                return None
            answer = requests.post(
                upstream + path, json=json.loads(body), timeout=30
            ).json()
            answer_partially(
                answer, lambda hit: hit.get("fields", {}).get("doc_id") in unseen
            )
            return 200, answer

        with InterceptFaultProxy(upstream, partial) as proxy:
            half_blind = BackendFactory.create_backend_with_dependencies(
                backend_class=VespaBackend,
                backend_config=BackendConfig(
                    backend_type="vespa",
                    url="http://localhost",
                    port=proxy.port,
                    tenant_id=TENANT_ID,
                ),
                config_manager=shared_memory_vespa["config_manager"],
                schema_loader=shared_memory_vespa["schema_loader"],
                backend_init_config={"config_port": shared_memory_vespa["config_port"]},
            )
            partly = GraphManager(
                backend_resolver=lambda: half_blind,
                tenant_id=TENANT_ID,
                schema_name=GRAPH_SCHEMA,
                embedder=_unserved_embedder(),
            )
            try:
                with pytest.raises(VespaSearchDegraded) as failure:
                    partly.delete_edges_from(gone)
                neighbors = partly.get_neighbors(hub)
            finally:
                half_blind.close()

        assert str(failure.value).startswith(
            f"Vespa searched only part of the documents [edges of {gone}]: "
        )
        assert "'non-ideal-state': True" in str(failure.value)
        assert stored(gone_edges) == [200] * 3
        # A reader still gets the part Vespa did answer.
        assert sorted(edge["doc_id"] for edge in neighbors["out_edges"]) == sorted(
            edge.doc_id for edge in gone_edges[missing:] + kept_edges
        )

        assert manager.delete_edges_from(gone) == 3
        assert (stored(gone_edges), stored(kept_edges)) == ([404] * 3, [200] * 2)
        assert manager.delete_edges_from(gone) == 0
