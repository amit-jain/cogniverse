"""KG-consumer agent integration tests against real GraphManager+Vespa.

The nine KG-aware agents must surface segment-level provenance correctly
through their public ``.<verb>(...)`` methods, against a pre-ingested set
of four fixtures (``marie_curie_30s``, ``curie_sorbonne_60s``,
``curie_birth_v1``, ``curie_birth_v2``).

Every test pins its output against a hand-reviewed golden file via
byte-equal JSON / text comparison. Re-record with ``RECORD_GOLDEN=1``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, List

import pytest

from cogniverse_agents.audit_explanation_agent import (
    AuditExplanationAgent,
    AuditExplanationDeps,
)
from cogniverse_agents.citation_tracing_agent import (
    CitationTracingAgent,
    CitationTracingDeps,
    CitationTracingInput,
)
from cogniverse_agents.contradiction_reconciliation_agent import (
    ContradictionReconciliationAgent,
    ContradictionReconciliationDeps,
    ContradictionReconciliationInput,
)
from cogniverse_agents.cross_tenant_comparison_agent import (
    CrossTenantComparisonAgent,
    CrossTenantComparisonDeps,
)
from cogniverse_agents.federated_query_agent import (
    FederatedQueryAgent,
    FederatedQueryDeps,
)
from cogniverse_agents.graph.graph_schema import (
    Edge,
    ExtractionResult,
    Mention,
    Node,
)
from cogniverse_agents.kg_traversal_agent import (
    KGTraversalDeps,
    KGTraversalInput,
    KnowledgeGraphTraversalAgent,
)
from cogniverse_agents.knowledge_summarization_agent import (
    KnowledgeSummarizationAgent,
    KnowledgeSummarizationDeps,
    KnowledgeSummarizationInput,
)
from cogniverse_agents.multi_document_synthesis_agent import (
    DocumentRef,
    MultiDocSynthesisDeps,
    MultiDocSynthesisInput,
    MultiDocumentSynthesisAgent,
)
from cogniverse_agents.temporal_reasoning_agent import (
    TemporalReasoningAgent,
    TemporalReasoningDeps,
    TemporalReasoningInput,
    TimeWindow,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.integration


# Reuse the canonical ``graph_manager`` fixture from the existing graph
# Vespa integration suite (it owns the Vespa container + pylate sidecar
# bring-up). Pytest discovers it via the shared conftest hierarchy.
# Re-export fixtures from the canonical graph Vespa integration suite so
# pytest discovers them in this module's namespace. The ``_reexport`` prefix
# keeps the imports out of the way; tests reference the fixtures by their
# canonical names via the assignments below.
from tests.agents.integration.test_graph_vespa_integration import (
    GRAPH_SCHEMA,
)
from tests.agents.integration.test_graph_vespa_integration import (
    graph_backend_resolver as _reexport_graph_backend_resolver,
)
from tests.agents.integration.test_graph_vespa_integration import (  # noqa: E402
    graph_manager as _reexport_graph_manager,
)
from tests.agents.integration.test_graph_vespa_integration import (
    graph_vespa as _reexport_graph_vespa,
)


def _memory_config_manager():
    """The injected ConfigManager every agent constructor requires."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


graph_backend_resolver = _reexport_graph_backend_resolver
graph_manager = _reexport_graph_manager
graph_vespa = _reexport_graph_vespa

# ---------------------------------------------------------------------------
# Golden file helper
# ---------------------------------------------------------------------------

GOLDEN_DIR = Path(__file__).parent / "goldens"
RECORD_GOLDEN = os.environ.get("RECORD_GOLDEN") == "1"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)


def assert_golden_json(actual: Any, name: str) -> None:
    """Byte-equal assertion for JSON-serialisable structures."""
    path = GOLDEN_DIR / name
    actual_json = _canonical_json(actual)
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual_json + "\n")
        return
    if not path.exists():
        pytest.fail(
            f"Golden file missing: {path}. Re-run with RECORD_GOLDEN=1 to record."
        )
    expected = path.read_text().rstrip("\n")
    assert actual_json == expected, (
        f"Golden mismatch for {name}\n--- expected ---\n{expected}\n"
        f"--- actual ---\n{actual_json}"
    )


def assert_golden_text(actual: str, name: str) -> None:
    """Byte-equal assertion for plain-text goldens."""
    path = GOLDEN_DIR / name
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual + ("\n" if not actual.endswith("\n") else ""))
        return
    if not path.exists():
        pytest.fail(
            f"Golden file missing: {path}. Re-run with RECORD_GOLDEN=1 to record."
        )
    expected = path.read_text().rstrip("\n")
    assert actual.rstrip("\n") == expected, (
        f"Golden mismatch for {name}\n--- expected ---\n{expected}\n"
        f"--- actual ---\n{actual}"
    )


# ---------------------------------------------------------------------------
# Pre-ingested fixture: build the four Curie clips once per module
# ---------------------------------------------------------------------------

_TENANT = "test_tenant"
_PINNED_TS = "2026-05-19T00:00:00+00:00"

# The inputs every agent call below is driven with. The golden pins in
# tests/agents/unit/test_integration_goldens.py read them from here so a
# fixture rename shows up as a failure instead of being absorbed.
SUBJECT = "Marie Curie"
CURIE_30S = "marie_curie_30s"
TRAVERSAL_TS_RANGE = (10.0, 20.0)
TIMELINE_VIDEOS = [CURIE_30S, "curie_sorbonne_60s", "curie_birth_v1"]
CONTRADICTION_PREDICATE = "born_in"
AUDIT_CLAIM = (SUBJECT, "discovered", "radium")
FEDERATED_SOURCES = ["acme", "acme_corp"]
CROSS_TENANT_TENANTS = ("acme", "globex")


def _mention(
    source_doc_id: str,
    segment_id: str,
    ts_start: float,
    ts_end: float,
    text: str,
    modality: str = "transcript",
) -> Mention:
    return Mention(
        source_doc_id=source_doc_id,
        segment_id=segment_id,
        ts_start=ts_start,
        ts_end=ts_end,
        modality=modality,
        evidence_span=text,
    )


def _edge(
    source: str,
    relation: str,
    target: str,
    source_doc_id: str,
    segment_id: str,
    ts_start: float,
    ts_end: float,
    evidence_span: str,
    confidence: float,
    modality: str = "transcript",
) -> Edge:
    return Edge(
        tenant_id=_TENANT,
        source=source,
        target=target,
        relation=relation,
        evidence_span=evidence_span,
        segment_id=segment_id,
        ts_start=ts_start,
        ts_end=ts_end,
        modality=modality,
        provenance="EXTRACTED",
        source_doc_id=source_doc_id,
        confidence=confidence,
        created_at=_PINNED_TS,
    )


def _build_curie_extraction() -> ExtractionResult:
    """Assemble the four-clip Curie KG fixture as a single ExtractionResult.

    Shared fixture layout:
      * ``marie_curie_30s`` seg_3 (12.0–18.5): discovered radium in 1898 at Sorbonne.
      * ``marie_curie_30s`` seg_4 (18.5–25.0): won Nobel Prize in Physics.
      * ``curie_sorbonne_60s`` seg_2 (10.0–20.0): professor at the Sorbonne in Paris.
      * ``curie_birth_v1`` seg_1 (0.0–10.0): born in Paris.
      * ``curie_birth_v2`` seg_1 (0.0–10.0): born in Warsaw.
    """
    span_30s_3 = "Marie Curie discovered radium in 1898 at the Sorbonne."
    span_30s_4 = "She later won the Nobel Prize in Physics."
    span_sorb = "Marie Curie was a professor at the Sorbonne in Paris."
    span_birth_paris = "Marie Curie was born in Paris."
    span_birth_warsaw = "Marie Curie was born in Warsaw."

    mentions_marie_curie = [
        _mention("marie_curie_30s", "seg_3", 12.0, 18.5, span_30s_3),
        _mention("marie_curie_30s", "seg_4", 18.5, 25.0, span_30s_4),
        _mention("curie_sorbonne_60s", "seg_2", 10.0, 20.0, span_sorb),
        _mention("curie_birth_v1", "seg_1", 0.0, 10.0, span_birth_paris),
        _mention("curie_birth_v2", "seg_1", 0.0, 10.0, span_birth_warsaw),
    ]

    nodes: List[Node] = [
        Node(
            tenant_id=_TENANT,
            name="Marie Curie",
            mentions=mentions_marie_curie,
            kind="entity",
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="radium",
            mentions=[
                _mention("marie_curie_30s", "seg_3", 12.0, 18.5, span_30s_3),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="1898",
            mentions=[
                _mention("marie_curie_30s", "seg_3", 12.0, 18.5, span_30s_3),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="Sorbonne",
            mentions=[
                _mention("marie_curie_30s", "seg_3", 12.0, 18.5, span_30s_3),
                _mention("curie_sorbonne_60s", "seg_2", 10.0, 20.0, span_sorb),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="Nobel Prize",
            mentions=[
                _mention("marie_curie_30s", "seg_4", 18.5, 25.0, span_30s_4),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="Paris",
            mentions=[
                _mention("curie_sorbonne_60s", "seg_2", 10.0, 20.0, span_sorb),
                _mention("curie_birth_v1", "seg_1", 0.0, 10.0, span_birth_paris),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
        Node(
            tenant_id=_TENANT,
            name="Warsaw",
            mentions=[
                _mention("curie_birth_v2", "seg_1", 0.0, 10.0, span_birth_warsaw),
            ],
            created_at=_PINNED_TS,
            updated_at=_PINNED_TS,
        ),
    ]

    edges: List[Edge] = [
        _edge(
            "Marie Curie",
            "discovered",
            "radium",
            "marie_curie_30s",
            "seg_3",
            12.0,
            18.5,
            span_30s_3,
            0.92,
        ),
        _edge(
            "Marie Curie",
            "discovered_in",
            "1898",
            "marie_curie_30s",
            "seg_3",
            12.0,
            18.5,
            span_30s_3,
            0.87,
        ),
        _edge(
            "Marie Curie",
            "worked_at",
            "Sorbonne",
            "marie_curie_30s",
            "seg_3",
            12.0,
            18.5,
            span_30s_3,
            0.88,
        ),
        _edge(
            "Marie Curie",
            "won",
            "Nobel Prize",
            "marie_curie_30s",
            "seg_4",
            18.5,
            25.0,
            span_30s_4,
            0.85,
        ),
        _edge(
            "Marie Curie",
            "professor_at",
            "Sorbonne",
            "curie_sorbonne_60s",
            "seg_2",
            10.0,
            20.0,
            span_sorb,
            0.83,
        ),
        _edge(
            "Marie Curie",
            "born_in",
            "Paris",
            "curie_birth_v1",
            "seg_1",
            0.0,
            10.0,
            span_birth_paris,
            0.89,
        ),
        _edge(
            "Marie Curie",
            "born_in",
            "Warsaw",
            "curie_birth_v2",
            "seg_1",
            0.0,
            10.0,
            span_birth_warsaw,
            0.91,
        ),
    ]

    return ExtractionResult(
        source_doc_id="curie_fixture_bundle",
        nodes=nodes,
        edges=edges,
    )


def _purge_graph_schema(http_port: int, schema_name: str) -> None:
    """Delete every document in the graph schema.

    The schema and tenant are shared with test_graph_vespa_integration,
    whose tests feed code-graph documents into the same session Vespa;
    the synthesis/comparison agents here group over the whole tenant, so
    leftover documents from sibling modules corrupt the goldens.
    """
    import requests

    url = (
        f"http://localhost:{http_port}/document/v1/graph_content/"
        f"{schema_name}/docid?selection=true&cluster=cogniverse_content"
    )
    while True:
        resp = requests.delete(url, timeout=30)
        resp.raise_for_status()
        continuation = resp.json().get("continuation")
        if not continuation:
            return
        url = (
            f"http://localhost:{http_port}/document/v1/graph_content/"
            f"{schema_name}/docid?selection=true&cluster=cogniverse_content"
            f"&continuation={continuation}"
        )


@pytest.fixture(scope="module")
def ingested_curie_graph(graph_manager):
    """Idempotently ingest the four-clip Curie fixture into the test KG.

    Deterministic edge ids mean re-running tests against an already-populated
    Vespa is a no-op write; the fixture still re-upserts so the test is
    self-contained when run in isolation.
    """
    manager, _http_port = graph_manager
    _purge_graph_schema(_http_port, GRAPH_SCHEMA)
    extraction = _build_curie_extraction()
    counts = manager.upsert(extraction)
    logger.info(
        "ingested_curie_graph: nodes=%d edges=%d",
        counts.get("nodes_upserted", 0),
        counts.get("edges_upserted", 0),
    )
    return manager


# ---------------------------------------------------------------------------
# Per-agent assertions
# ---------------------------------------------------------------------------


def _edge_id_of(
    extraction: ExtractionResult, source: str, relation: str, target: str
) -> str:
    """Find the Edge with matching (source, relation, target) and return its edge_id."""
    from cogniverse_agents.graph.graph_schema import normalize_name

    src_id = normalize_name(source)
    tgt_id = normalize_name(target)
    for e in extraction.edges:
        if (
            e.source_node_id == src_id
            and e.relation == relation
            and e.target_node_id == tgt_id
        ):
            return e.edge_id
    raise KeyError(f"No edge for ({source}, {relation}, {target})")


class TestKGConsumerAgentsSegmentProvenance:
    """Every KG-consumer agent surfaces structured Mention/Edge data."""

    def test_kg_traversal_temporal_filter(self, ingested_curie_graph):
        """KGTraversalAgent.traverse with video_id + ts_range filter."""
        agent = KnowledgeGraphTraversalAgent(
            deps=KGTraversalDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.traverse(
            SUBJECT,
            filters={
                "video_id": CURIE_30S,
                "ts_range": TRAVERSAL_TS_RANGE,
            },
        )
        assert_golden_json(result, "kg_traversal_curie_temporal.json")

    def test_kg_traversal_no_filter(self, ingested_curie_graph):
        """KGTraversalAgent.traverse without filters covers all four clips."""
        agent = KnowledgeGraphTraversalAgent(
            deps=KGTraversalDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.traverse(SUBJECT)
        assert_golden_json(result, "kg_traversal_curie_all.json")

    @pytest.mark.asyncio
    async def test_kg_traversal_dispatch_consults_bound_graph(
        self, ingested_curie_graph
    ):
        """The dispatch path (_process_impl) must consult the bound Vespa KG —
        not only mem0. Previously the graph methods were never called from
        dispatch, so an agent with a graph but no mem0 returned an empty graph.
        Every edge the Vespa KG yields for the seed must surface in the output.
        """
        agent = KnowledgeGraphTraversalAgent(
            deps=KGTraversalDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)

        kg_edges = {
            (e["source"], e["relation"], e["target"])
            for e in agent.traverse("Marie Curie")["edges"]
        }
        assert kg_edges, "fixture graph yielded no Marie Curie edges"

        out = await agent._process_impl(
            KGTraversalInput(start_subject_key="Marie Curie", tenant_id="test:unit")
        )
        dispatch_edges = {
            (e.from_subject_key, e.relation, e.to_subject_key) for e in out.edges
        }
        assert kg_edges <= dispatch_edges, (
            f"dispatch path missed KG edges: {kg_edges - dispatch_edges}"
        )

    def test_temporal_reasoning_compare_over_time(self, ingested_curie_graph):
        """TemporalReasoningAgent.compare_over_time yields ordered timeline."""
        agent = TemporalReasoningAgent(
            deps=TemporalReasoningDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.compare_over_time(
            node_name=SUBJECT,
            videos=TIMELINE_VIDEOS,
        )
        assert_golden_json(result, "temporal_reasoning_curie.json")

    @pytest.mark.asyncio
    async def test_temporal_dispatch_surfaces_kg_timeline(self, ingested_curie_graph):
        """The dispatch path (_process_impl) must surface the bound KG's media
        timeline in ``kg_timeline``, complementary to mem0 window views. With no
        mem0 bound, window_views is empty but kg_timeline must carry every
        grounded claim the all-videos compare_over_time yields for the subject.
        """
        agent = TemporalReasoningAgent(
            deps=TemporalReasoningDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)

        direct = {
            (e["video_id"], e["segment_id"], e["claim"])
            for e in agent.compare_over_time("Marie Curie")["timeline"]
        }
        assert direct, "fixture graph yielded no Marie Curie timeline claims"

        out = await agent._process_impl(
            TemporalReasoningInput(
                subject_key="Marie Curie",
                tenant_id="test:unit",
                windows=[
                    TimeWindow(label="w1", start="2026-01-01T00:00:00+00:00"),
                    TimeWindow(label="w2", start="2026-06-01T00:00:00+00:00"),
                ],
            )
        )
        dispatch = {(e.video_id, e.segment_id, e.claim) for e in out.kg_timeline}
        assert dispatch == direct, (
            f"dispatch kg_timeline != direct compare_over_time: "
            f"missing={direct - dispatch} extra={dispatch - direct}"
        )

    def test_knowledge_route_bind_graph_wires_manager(
        self, ingested_curie_graph, monkeypatch
    ):
        """The admin-router helper ``knowledge._bind_graph`` must bind the
        tenant's GraphManager onto the agent. Regression guard: those routes
        previously called ``_process_impl`` without binding the graph, so the
        ``kg_*`` complement fields came back silently empty. Combined with the
        dispatch tests above (bound graph -> kg_* surfaces), this proves the
        full HTTP route -> bind -> kg_* path.
        """
        import cogniverse_runtime.routers.graph as graph_router
        from cogniverse_runtime.routers.knowledge import _bind_graph

        monkeypatch.setattr(
            graph_router,
            "get_graph_manager",
            lambda tid, deploy=False: ingested_curie_graph,
        )
        agent = TemporalReasoningAgent(
            deps=TemporalReasoningDeps(), config_manager=_memory_config_manager()
        )
        assert agent._graph_manager is None
        _bind_graph(agent, "test:unit")
        assert agent._graph_manager is ingested_curie_graph

    def test_citation_tracing_trace(self, ingested_curie_graph):
        """CitationTracingAgent.trace(edge_id) returns one grounded step."""
        extraction = _build_curie_extraction()
        edge_id = _edge_id_of(extraction, *AUDIT_CLAIM)
        agent = CitationTracingAgent(deps=CitationTracingDeps())
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.trace(claim_id=edge_id)
        assert_golden_json(result, "citation_chain_discovered.json")

    def test_trace_fetches_edge_directly_not_full_visit(
        self, ingested_curie_graph, monkeypatch
    ):
        """trace resolves the claim via a single edge GET, never a full
        edge visit. A bogus claim_id resolves to no edge and an empty chain."""
        extraction = _build_curie_extraction()
        edge_id = _edge_id_of(extraction, "Marie Curie", "discovered", "radium")
        agent = CitationTracingAgent(deps=CitationTracingDeps())
        agent.set_graph_manager(ingested_curie_graph)

        visited_doc_types: List[str] = []
        real_visit = ingested_curie_graph._visit

        def spy_visit(doc_type, *args, **kwargs):
            visited_doc_types.append(doc_type)
            return real_visit(doc_type, *args, **kwargs)

        monkeypatch.setattr(ingested_curie_graph, "_visit", spy_visit)

        result = agent.trace(claim_id=edge_id)
        assert len(result["chain"]) == 1
        assert result["chain"][0]["predicate"] == "discovered"
        assert "edge" not in visited_doc_types

        missing = agent.trace(claim_id="deadbeefdeadbeef")
        assert missing == {"chain": []}
        assert "edge" not in visited_doc_types

    @pytest.mark.asyncio
    async def test_citation_dispatch_surfaces_kg_grounding(self, ingested_curie_graph):
        """The dispatch path (_process_impl) must surface the bound KG's
        segment-level grounding for ``claim_id`` in ``kg_primary_sources``,
        complementary to the mem0 provenance walk over ``memory_id``.
        """
        extraction = _build_curie_extraction()
        edge_id = _edge_id_of(extraction, "Marie Curie", "discovered", "radium")
        agent = CitationTracingAgent(deps=CitationTracingDeps())
        agent.set_graph_manager(ingested_curie_graph)

        direct = {
            (
                s["source_doc_id"],
                s["segment_id"],
                s["node_name"],
                s["predicate"],
                s["evidence_span"],
            )
            for s in agent.trace(claim_id=edge_id)["chain"]
        }
        assert direct, "fixture graph yielded no grounding for the claim"

        out = await agent._process_impl(
            CitationTracingInput(
                memory_id="nonexistent-mem0-id",
                claim_id=edge_id,
                tenant_id="test:unit",
            )
        )
        dispatch = {
            (s.source_doc_id, s.segment_id, s.node_name, s.predicate, s.evidence_span)
            for s in out.kg_primary_sources
        }
        assert dispatch == direct, (
            f"dispatch kg_primary_sources != direct trace: "
            f"missing={direct - dispatch} extra={dispatch - direct}"
        )

    def test_contradiction_reconciliation_detect(self, ingested_curie_graph):
        """ContradictionReconciliationAgent.detect groups conflicting Edges."""
        agent = ContradictionReconciliationAgent(deps=ContradictionReconciliationDeps())
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.detect(node_name=SUBJECT, predicate=CONTRADICTION_PREDICATE)
        assert_golden_json(result, "contradiction_curie_birth.json")

    @pytest.mark.asyncio
    async def test_contradiction_dispatch_surfaces_kg_conflicts(
        self, ingested_curie_graph
    ):
        """The dispatch path (_process_impl) must surface the bound KG's
        conflict entries for ``(subject_key, predicate)`` in
        ``kg_conflict_entries``, complementary to mem0 member reconciliation.
        Marie Curie born_in has the Paris/Warsaw conflict in the fixture.
        """
        agent = ContradictionReconciliationAgent(deps=ContradictionReconciliationDeps())
        agent.set_graph_manager(ingested_curie_graph)

        direct = {
            (e["video_id"], e["segment_id"], e["value"], e["confidence"])
            for e in agent.detect("Marie Curie", "born_in")["conflict_set"]["entries"]
        }
        assert len(direct) == 2, f"expected Paris/Warsaw conflict, got {direct}"

        out = await agent._process_impl(
            ContradictionReconciliationInput(
                target_kind="kg_edge",
                tenant_id="test:unit",
                subject_key="Marie Curie",
                predicate="born_in",
                conflict_member_ids=["nonexistent-a", "nonexistent-b"],
            )
        )
        dispatch = {
            (e.video_id, e.segment_id, e.value, e.confidence)
            for e in out.kg_conflict_entries
        }
        assert dispatch == direct, (
            f"dispatch kg_conflict_entries != direct detect: "
            f"missing={direct - dispatch} extra={dispatch - direct}"
        )

    def test_multi_document_synthesis_synthesize(self, ingested_curie_graph):
        """MultiDocumentSynthesisAgent.synthesize groups claims by video."""
        agent = MultiDocumentSynthesisAgent(
            deps=MultiDocSynthesisDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.synthesize(query="Marie Curie biography")
        assert_golden_json(result, "multidoc_synthesis_curie.json")

    @pytest.mark.asyncio
    async def test_multidoc_dispatch_surfaces_kg_groups(self, ingested_curie_graph):
        """The dispatch path (_process_impl) must surface the bound KG's claim
        groups in ``kg_claim_groups``, complementary to the mem0 document
        synthesis. With no mem0 the input doc is unresolvable, but the KG groups
        must still equal what synthesize() yields directly.
        """
        agent = MultiDocumentSynthesisAgent(
            deps=MultiDocSynthesisDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)

        direct = {
            (g["video_id"], tuple(g["segment_ids"]), tuple(g["claims"]))
            for g in agent.synthesize(query="")["groups"]
        }
        assert direct, "fixture graph yielded no claim groups"

        out = await agent._process_impl(
            MultiDocSynthesisInput(
                query="Marie Curie biography",
                tenant_id="test:unit",
                documents=[DocumentRef(memory_id="nonexistent-mem0-id")],
                persist=False,
            )
        )
        dispatch = {
            (g.video_id, tuple(g.segment_ids), tuple(g.claims))
            for g in out.kg_claim_groups
        }
        assert dispatch == direct, (
            f"dispatch kg_claim_groups != direct synthesize: "
            f"missing={direct - dispatch} extra={dispatch - direct}"
        )

    def test_audit_explanation_explain(self, ingested_curie_graph):
        """AuditExplanationAgent.explain renders the canonical claim block."""
        extraction = _build_curie_extraction()
        edge_id = _edge_id_of(extraction, *AUDIT_CLAIM)
        agent = AuditExplanationAgent(deps=AuditExplanationDeps())
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.explain(answer_id=edge_id)
        assert_golden_text(result["text"], "audit_explanation_curie.txt")

    def test_knowledge_summarization_summarize(self, ingested_curie_graph):
        """KnowledgeSummarizationAgent.summarize emits per-segment lines."""
        agent = KnowledgeSummarizationAgent(
            deps=KnowledgeSummarizationDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)
        result = agent.summarize(video_id=CURIE_30S)
        assert_golden_text(result["text"], "knowledge_summary_curie.txt")

    @pytest.mark.asyncio
    async def test_summarization_dispatch_surfaces_kg_videos(
        self, ingested_curie_graph
    ):
        """The dispatch path (_process_impl) must surface a per-video KG claim
        summary for every video mentioning the requested subject, in
        ``kg_video_summaries``, complementary to the mem0 summary. With no mem0
        the summary is empty but kg_video_summaries must cover every Marie Curie
        video and match summarize() per video.
        """
        from cogniverse_agents.graph.graph_schema import normalize_name

        agent = KnowledgeSummarizationAgent(
            deps=KnowledgeSummarizationDeps(), config_manager=_memory_config_manager()
        )
        agent.set_graph_manager(ingested_curie_graph)

        videos = sorted(
            {
                str(e.get("source_doc_id") or "")
                for e in ingested_curie_graph._visit_edges(
                    source_node_id=normalize_name("Marie Curie")
                )
                if e.get("source_doc_id")
            }
        )
        assert videos, "fixture graph yielded no Marie Curie videos"
        expected = {(v, agent.summarize(v)["text"]) for v in videos}

        out = await agent._process_impl(
            KnowledgeSummarizationInput(
                subject_keys=["Marie Curie"],
                title="Marie Curie knowledge",
                tenant_id="test:unit",
                actor_id="test-actor",
                promote=False,
            )
        )
        dispatch = {(s.video_id, s.text) for s in out.kg_video_summaries}
        assert dispatch == expected, (
            f"dispatch kg_video_summaries != per-video summarize: "
            f"missing={expected - dispatch} extra={dispatch - expected}"
        )

    def test_federated_query_query(self, ingested_curie_graph):
        """FederatedQueryAgent.query merges nodes across overlays."""
        agent = FederatedQueryAgent(
            deps=FederatedQueryDeps(), config_manager=_memory_config_manager()
        )
        # Bind the same GraphManager under two logical names so the
        # federated path exercises the cross-source merge (the dedupe is
        # what's under test here, not the multi-Vespa fan-out).
        agent.set_graph_managers(
            {name: ingested_curie_graph for name in FEDERATED_SOURCES}
        )
        result = agent.query(SUBJECT, FEDERATED_SOURCES)
        assert_golden_json(result, "federated_curie.json")

    def test_cross_tenant_comparison_compare(self, ingested_curie_graph):
        """CrossTenantComparisonAgent.compare diffs tenant node sets."""
        agent = CrossTenantComparisonAgent(deps=CrossTenantComparisonDeps())
        # Same dedupe rationale as the federated query test — bind the
        # same manager under both tenant names. The diff will report all
        # nodes as shared which is captured in the locked golden (and
        # serves as the regression marker for any future symmetric-overlay
        # change).
        agent.set_graph_managers(
            {name: ingested_curie_graph for name in CROSS_TENANT_TENANTS}
        )
        result = agent.compare(*CROSS_TENANT_TENANTS)
        assert_golden_json(result, "cross_tenant_curie.json")
