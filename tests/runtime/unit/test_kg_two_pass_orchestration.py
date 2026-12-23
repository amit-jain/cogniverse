"""Two-pass per-segment KG extraction preserves the serial coreference order.

The extraction parallelises pass 1 (entities) and pass 2 (claims). The
coreference prior pool each segment's claim pass sees MUST be exactly the entity
names from the EARLIER segments (0..N-1) — the same feed-forward the serial loop
provided, so a pronoun still binds to a name introduced in an earlier segment.
This drives the real ``_extract_graph_per_segment_inner`` and pins both that
reconstruction and the segment-ordered accumulation of nodes and back-refs.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import dspy
import pytest

from cogniverse_agents.graph.claim_extractor import ClaimExtractor
from cogniverse_agents.graph.doc_extractor import ClaimExtractionResult, DocExtractor
from cogniverse_agents.graph.graph_manager import GraphManager
from cogniverse_agents.graph.graph_schema import (
    CLAIM_SEGMENT_MODALITIES,
    OCR_MODALITY,
    TRANSCRIPT_MODALITY,
    VLM_MODALITY,
    Edge,
    ExtractionResult,
    Node,
    normalize_name,
)
from cogniverse_runtime.routers import ingestion

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture
def processing_results():
    return {
        "transcript": {
            "segments": [
                {
                    "start": 0.1,
                    "end": 0.9,
                    "text": "T0X transcript claim 0",
                },
                {
                    "start": 10.1,
                    "end": 10.9,
                    "text": "T1X transcript claim 1",
                },
                {
                    "start": 20.1,
                    "end": 20.9,
                    "text": "T2X transcript claim 2",
                },
            ]
        },
        "descriptions": {
            "descriptions": {
                "10": "V10X frame description 10",
                "11": "V11X frame description 11",
                "12": "V12X frame description 12",
                "13": "V13X frame description 13",
                "14": "V14X frame description 14",
            }
        },
        "keyframes": {
            "keyframes": [
                {
                    "frame_id": 0,
                    "timestamp": 0.0,
                    "ocr_text": "O0X OCR caption 0",
                },
                {
                    "frame_id": 1,
                    "timestamp": 10.0,
                    "caption": "O1X OCR caption 1",
                },
                {
                    "frame_id": 2,
                    "timestamp": 20.0,
                },
            ]
        },
    }


def _record(i: int):
    return SimpleNamespace(
        text=f"segment {i} text",
        segment_anchor=SimpleNamespace(
            segment_id=f"s{i}",
            modality="document",
            ts_start=float(i),
            ts_end=float(i) + 1.0,
            source_doc_id="doc1",
        ),
    )


def _graph_manager_stand_in(backend_resolver):
    """A stand-in carrying exactly GraphManager's attribute set.

    ``spec`` makes a reach into an attribute the real class lacks raise
    AttributeError here, as it does in the ingestor."""
    mgr = MagicMock(spec=GraphManager)
    type(mgr).backend_resolver = property(lambda self: backend_resolver)
    return mgr


@pytest.mark.asyncio
async def test_claims_skip_non_transcript_segments_and_keep_entities(
    processing_results, monkeypatch
):
    records = list(ingestion._iter_segments_for_graph(processing_results, "doc1"))
    assert [r.segment_anchor.modality for r in records] == [
        TRANSCRIPT_MODALITY,
        TRANSCRIPT_MODALITY,
        TRANSCRIPT_MODALITY,
        VLM_MODALITY,
        VLM_MODALITY,
        VLM_MODALITY,
        VLM_MODALITY,
        VLM_MODALITY,
        OCR_MODALITY,
        OCR_MODALITY,
    ]

    entity_calls: list[tuple[str, str, str]] = []
    claim_calls: list[tuple[str, str, str]] = []

    class _RecordingGliner:
        def predict_entities(self, chunk, labels, threshold):
            return [
                {
                    "text": chunk.split()[0],
                    "label": "Concept",
                    "score": 0.99,
                }
            ]

    class _ClaimsModule:
        def __call__(self, **kwargs):
            subject = kwargs["entity_hints"][0]
            return dspy.Prediction(
                claims=[
                    {
                        "subject": subject,
                        "predicate": "won",
                        "object": f"{subject}_claim",
                        "evidence_span": kwargs["text_segment"],
                        "confidence": 0.9,
                    }
                ]
            )

    class RecordingClaimExtractor(ClaimExtractor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._cot_module = _ClaimsModule()

    class RecordingDocExtractor(DocExtractor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._gliner = _RecordingGliner()

        def extract_entities_from_text(
            self, *, text, tenant_id, source_doc_id, segment_anchor
        ):
            entity_calls.append(
                (segment_anchor.segment_id, segment_anchor.modality, text)
            )
            return super().extract_entities_from_text(
                text=text,
                tenant_id=tenant_id,
                source_doc_id=source_doc_id,
                segment_anchor=segment_anchor,
            )

        def extract_claims_from_text(
            self,
            *,
            text,
            segment_entities,
            prior_entities,
            tenant_id,
            source_doc_id,
            segment_anchor,
        ):
            claim_calls.append(
                (segment_anchor.segment_id, segment_anchor.modality, text)
            )
            return super().extract_claims_from_text(
                text=text,
                segment_entities=segment_entities,
                prior_entities=prior_entities,
                tenant_id=tenant_id,
                source_doc_id=source_doc_id,
                segment_anchor=segment_anchor,
            )

    class StubLinker:
        def link(self, combined):
            return combined

    entity_order = {
        record.segment_anchor.segment_id: idx for idx, record in enumerate(records)
    }
    expected_entity_calls = [
        (record.segment_anchor.segment_id, record.segment_anchor.modality, record.text)
        for record in records
    ]
    expected_claim_calls = [
        (record.segment_anchor.segment_id, record.segment_anchor.modality, record.text)
        for record in records
        if record.segment_anchor.modality in CLAIM_SEGMENT_MODALITIES
    ]
    expected_backrefs = {}
    for record in records:
        source_token = record.text.split()[0]
        expected_backrefs[record.segment_anchor.segment_id] = {
            "entity_ids": [normalize_name(source_token)],
            "relation_ids": [],
            "claim_ids": [],
        }
        if record.segment_anchor.modality not in CLAIM_SEGMENT_MODALITIES:
            continue
        edge = Edge(
            tenant_id="acme:acme",
            source=source_token,
            target=f"{source_token}_claim",
            relation="won",
            evidence_span=record.text,
            segment_id=record.segment_anchor.segment_id,
            ts_start=record.segment_anchor.ts_start,
            ts_end=record.segment_anchor.ts_end,
            modality=record.segment_anchor.modality,
            source_doc_id="doc1",
            confidence=0.9,
        )
        # The entity only the claim names is linked where the claim is.
        expected_backrefs[record.segment_anchor.segment_id]["entity_ids"].append(
            normalize_name(f"{source_token}_claim")
        )
        expected_backrefs[record.segment_anchor.segment_id]["relation_ids"] = [
            edge.edge_id
        ]
        expected_backrefs[record.segment_anchor.segment_id]["claim_ids"] = [
            edge.edge_id
        ]

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )
    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)

    mgr = _graph_manager_stand_in(backend_resolver=lambda: SimpleNamespace())
    mgr.upsert.side_effect = lambda linked: {
        "nodes_upserted": len(linked.nodes),
        "edges_upserted": len(linked.edges),
        "failed_ids": [],
    }
    graph_router = SimpleNamespace(_graph_manager_factory=lambda t: mgr)

    result = await ingestion._extract_graph_per_segment_inner(
        processing_results=processing_results,
        source_doc_id="doc1",
        tenant_id="acme:acme",
        config_manager=SimpleNamespace(),
        DocExtractor=RecordingDocExtractor,
        ClaimExtractor=RecordingClaimExtractor,
        CrossModalLinker=StubLinker,
        ExtractionResult=ExtractionResult,
        graph_router=graph_router,
    )

    assert set(result) == {
        "nodes_upserted",
        "edges_upserted",
        "graph_failed",
        "backrefs_by_segment",
        "claim_segments_skipped_by_modality",
        "claim_segments_failed",
    }
    assert result["claim_segments_failed"] == 0
    # Ten names, and the three entities only a claim names.
    assert result["nodes_upserted"] == 13
    assert result["edges_upserted"] == 3
    assert result["graph_failed"] == 0
    assert result["claim_segments_skipped_by_modality"] == 7
    assert (
        sorted(entity_calls, key=lambda call: entity_order[call[0]])
        == expected_entity_calls
    )
    assert sorted(claim_calls) == expected_claim_calls
    assert result["backrefs_by_segment"] == expected_backrefs


@pytest.mark.asyncio
async def test_claim_pass_prior_pool_is_earlier_segments_entities(monkeypatch):
    records = [_record(i) for i in range(3)]
    monkeypatch.setattr(
        ingestion, "_iter_segments_for_graph", lambda pr, sd: iter(records)
    )
    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)

    recorded_priors: dict[str, list[str]] = {}

    class StubClaim:
        def __init__(self, **kwargs):
            pass

    class StubDoc:
        def __init__(self, **kwargs):
            pass

        def extract_entities_from_text(
            self, *, text, tenant_id, source_doc_id, segment_anchor
        ):
            name = f"Ent_{segment_anchor.segment_id}"
            node = SimpleNamespace(name=name, node_id=name.lower())
            return SimpleNamespace(nodes=[node], per_chunk_entity_names=[[name]])

        def extract_claims_from_text(
            self,
            *,
            text,
            segment_entities,
            prior_entities,
            tenant_id,
            source_doc_id,
            segment_anchor,
        ):
            recorded_priors[segment_anchor.segment_id] = list(prior_entities)
            return ClaimExtractionResult()

    class StubLinker:
        def link(self, combined):
            return combined

    StubResult = ExtractionResult

    mgr = _graph_manager_stand_in(backend_resolver=lambda: SimpleNamespace())
    mgr.upsert.side_effect = lambda linked: {
        "nodes_upserted": len(linked.nodes),
        "edges_upserted": 0,
        "failed_ids": [],
    }
    graph_router = SimpleNamespace(_graph_manager_factory=lambda t: mgr)

    result = await ingestion._extract_graph_per_segment_inner(
        processing_results={},
        source_doc_id="doc1",
        tenant_id="acme:acme",
        config_manager=SimpleNamespace(),
        DocExtractor=StubDoc,
        ClaimExtractor=StubClaim,
        CrossModalLinker=StubLinker,
        ExtractionResult=StubResult,
        graph_router=graph_router,
    )

    # The coreference prior each segment's claim pass saw = the earlier segments'
    # entity names, in order — identical to the serial entity_pool feed-forward.
    assert recorded_priors["s0"] == []
    assert recorded_priors["s1"] == ["Ent_s0"]
    assert recorded_priors["s2"] == ["Ent_s0", "Ent_s1"]

    # All three segments' nodes were accumulated and upserted.
    assert result["nodes_upserted"] == 3

    # Back-refs recorded per segment with each segment's own entity id.
    br = result["backrefs_by_segment"]
    assert br["s0"]["entity_ids"] == ["ent_s0"]
    assert br["s1"]["entity_ids"] == ["ent_s1"]
    assert br["s2"]["entity_ids"] == ["ent_s2"]


@pytest.mark.asyncio
async def test_claim_failure_count_surfaces_on_pipeline_result(monkeypatch):
    records = [_record(i) for i in range(2)]
    monkeypatch.setattr(
        ingestion, "_iter_segments_for_graph", lambda pr, sd: iter(records)
    )
    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)

    claim_calls: list[str] = []

    class StubDoc:
        def __init__(self, **kwargs):
            pass

        def extract_entities_from_text(
            self, *, text, tenant_id, source_doc_id, segment_anchor
        ):
            name = f"Ent_{segment_anchor.segment_id}"
            node = SimpleNamespace(name=name, node_id=name.lower())
            return SimpleNamespace(nodes=[node], per_chunk_entity_names=[[name]])

        def extract_claims_from_text(
            self,
            *,
            text,
            segment_entities,
            prior_entities,
            tenant_id,
            source_doc_id,
            segment_anchor,
        ):
            del text, segment_entities, prior_entities, tenant_id, source_doc_id
            claim_calls.append(segment_anchor.segment_id)
            if segment_anchor.segment_id == "s0":
                return ClaimExtractionResult([], claim_segments_failed=1)
            return ClaimExtractionResult(
                [
                    Edge(
                        tenant_id="acme:acme",
                        source="Ent_s1",
                        target="Target",
                        relation="rel",
                        evidence_span="e",
                        segment_id=segment_anchor.segment_id,
                        ts_start=segment_anchor.ts_start,
                        ts_end=segment_anchor.ts_end,
                        modality=segment_anchor.modality,
                        source_doc_id=segment_anchor.source_doc_id,
                    )
                ],
                claim_segments_failed=0,
            )

    class StubClaim:
        def __init__(self, **kwargs):
            pass

    class StubLinker:
        def link(self, combined):
            return combined

    StubResult = ExtractionResult

    mgr = MagicMock(spec=GraphManager)
    mgr.upsert.side_effect = lambda linked: {
        "nodes_upserted": len(linked.nodes),
        "edges_upserted": len(linked.edges),
        "failed_ids": [],
    }
    _backend = SimpleNamespace()
    type(mgr).backend_resolver = property(lambda self: lambda: _backend)
    graph_router = SimpleNamespace(_graph_manager_factory=lambda t: mgr)

    result = await ingestion._extract_graph_per_segment_inner(
        processing_results={},
        source_doc_id="doc1",
        tenant_id="acme:acme",
        config_manager=SimpleNamespace(),
        DocExtractor=StubDoc,
        ClaimExtractor=StubClaim,
        CrossModalLinker=StubLinker,
        ExtractionResult=StubResult,
        graph_router=graph_router,
    )

    assert claim_calls == ["s0", "s1"]
    assert result["claim_segments_failed"] == 1
    # Two names, and the entity only the claim names.
    assert result["nodes_upserted"] == 3
    assert result["edges_upserted"] == 1


@pytest.mark.asyncio
async def test_entity_pass_failure_settles_siblings(monkeypatch):
    """A segment's entity-extraction failure (e.g. a total GLiNER outage) must
    settle the sibling segments before propagating — a bare gather raises the
    first failure while sibling to_thread KG calls keep running detached in the
    shared executor, throttling unrelated offloads under a hung sidecar."""
    records = [_record(i) for i in range(3)]
    monkeypatch.setattr(
        ingestion, "_iter_segments_for_graph", lambda pr, sd: iter(records)
    )
    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)
    monkeypatch.setattr(ingestion, "_KG_NAMES_CONCURRENCY", len(records))

    sibling_finished = threading.Event()

    class StubDoc:
        def __init__(self, **kwargs):
            pass

        def extract_entities_from_text(
            self, *, text, tenant_id, source_doc_id, segment_anchor
        ):
            if segment_anchor.segment_id == "s0":
                time.sleep(0.02)
                raise RuntimeError("total GLiNER outage")
            if segment_anchor.segment_id == "s2":
                time.sleep(0.2)  # outlives s0's fast failure
                sibling_finished.set()
            name = f"Ent_{segment_anchor.segment_id}"
            node = SimpleNamespace(name=name, node_id=name.lower())
            return SimpleNamespace(nodes=[node], per_chunk_entity_names=[[name]])

        def extract_claims_from_text(self, **kwargs):
            return ClaimExtractionResult()

    class StubClaim:
        def __init__(self, **kwargs):
            pass

    class StubLinker:
        def link(self, combined):
            return combined

    StubResult = ExtractionResult

    mgr = _graph_manager_stand_in(backend_resolver=lambda: SimpleNamespace())
    mgr.upsert.side_effect = lambda linked: {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "failed_ids": [],
    }
    graph_router = SimpleNamespace(_graph_manager_factory=lambda t: mgr)

    with pytest.raises(RuntimeError, match="total GLiNER outage"):
        await ingestion._extract_graph_per_segment_inner(
            processing_results={},
            source_doc_id="doc1",
            tenant_id="acme:acme",
            config_manager=SimpleNamespace(),
            DocExtractor=StubDoc,
            ClaimExtractor=StubClaim,
            CrossModalLinker=StubLinker,
            ExtractionResult=StubResult,
            graph_router=graph_router,
        )

    # If the failure orphaned the siblings, s2's 0.2s thread would still be
    # running here (s0 failed at ~0.02s). The event being set proves the
    # orchestration settled every segment before it raised.
    assert sibling_finished.is_set()


@pytest.mark.asyncio
async def test_all_claim_segments_failed_raise(monkeypatch):
    records = [_record(i) for i in range(2)]
    monkeypatch.setattr(
        ingestion, "_iter_segments_for_graph", lambda pr, sd: iter(records)
    )
    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)

    claim_calls: list[str] = []

    class StubDoc:
        def __init__(self, **kwargs):
            pass

        def extract_entities_from_text(
            self, *, text, tenant_id, source_doc_id, segment_anchor
        ):
            name = f"Ent_{segment_anchor.segment_id}"
            node = SimpleNamespace(name=name, node_id=name.lower())
            return SimpleNamespace(nodes=[node], per_chunk_entity_names=[[name]])

        def extract_claims_from_text(self, **kwargs):
            claim_calls.append(kwargs["segment_anchor"].segment_id)
            return ClaimExtractionResult([], claim_segments_failed=1)

    class StubClaim:
        def __init__(self, **kwargs):
            pass

    class StubLinker:
        def link(self, combined):
            return combined

    StubResult = ExtractionResult

    mgr = MagicMock(spec=GraphManager)
    mgr.upsert.return_value = {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "failed_ids": [],
    }
    _backend = SimpleNamespace()
    type(mgr).backend_resolver = property(lambda self: lambda: _backend)
    graph_router = SimpleNamespace(_graph_manager_factory=lambda t: mgr)

    with pytest.raises(
        RuntimeError,
        match=r"^claim extraction failed for source 'doc1' across 2 segments$",
    ):
        await ingestion._extract_graph_per_segment_inner(
            processing_results={},
            source_doc_id="doc1",
            tenant_id="acme:acme",
            config_manager=SimpleNamespace(),
            DocExtractor=StubDoc,
            ClaimExtractor=StubClaim,
            CrossModalLinker=StubLinker,
            ExtractionResult=StubResult,
            graph_router=graph_router,
        )

    assert claim_calls == ["s0", "s1"]
    mgr.upsert.assert_not_called()


class _RecordingSpan:
    def __init__(self):
        self.attributes: dict = {}
        self.status = None
        self.exceptions: list = []

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def record_exception(self, exc):
        self.exceptions.append(exc)

    def set_status(self, status):
        self.status = status


@pytest.mark.asyncio
async def test_span_wrapper_propagates_claim_failure_with_zero_counts(monkeypatch):
    """When every segment's claim pass fails, the wrapper re-raises the inner
    RuntimeError verbatim and still stamps zero counts on the span; a
    ``finally`` that itself raises would replace the cause with its own
    error."""
    from contextlib import contextmanager

    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_runtime.routers import graph as graph_router

    span = _RecordingSpan()
    span_calls: list[tuple] = []

    class _Manager:
        @contextmanager
        def span(self, name, tenant_id, **kwargs):
            span_calls.append(
                (name, tenant_id, kwargs["component"], kwargs["attributes"])
            )
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                raise

    monkeypatch.setattr(
        telemetry_manager_module, "get_telemetry_manager", lambda **kw: _Manager()
    )
    monkeypatch.setattr(graph_router, "_graph_manager_factory", lambda tenant: object())

    async def _inner_all_segments_failed(**kwargs):
        raise RuntimeError(
            "claim extraction failed for source 'doc1' across 1 segments"
        )

    monkeypatch.setattr(
        ingestion, "_extract_graph_per_segment_inner", _inner_all_segments_failed
    )

    with pytest.raises(
        RuntimeError,
        match=r"^claim extraction failed for source 'doc1' across 1 segments$",
    ) as raised:
        await ingestion._extract_graph_per_segment(
            processing_results={},
            source_doc_id="doc1",
            tenant_id="acme:acme",
            config_manager=SimpleNamespace(),
        )

    assert raised.value.__context__ is None
    assert span_calls == [
        (
            "pipeline.kg.extract_per_segment",
            "acme:acme",
            "pipeline",
            {"kg.source_doc_id": "doc1"},
        )
    ]
    assert [type(e).__name__ for e in span.exceptions] == ["RuntimeError"]
    duration_ms = span.attributes.pop("duration_ms")
    assert isinstance(duration_ms, int) and 0 <= duration_ms < 10_000
    assert span.attributes == {
        "kg.nodes_count": 0,
        "kg.edges_count": 0,
        "kg.failed_count": 0,
        "kg.claim_segments_failed": 0,
        "kg.segments_count": 0,
    }


# One paragraph per piece: each is over half the 2,000-character piece limit,
# so no two share a piece.
LONG_DOCUMENT_PIECES = 24


def _long_document() -> str:
    return "\n\n".join(
        f"Name{i:02d} {'reports on the survey. ' * 60}".strip()
        for i in range(LONG_DOCUMENT_PIECES)
    )


class _PieceGliner:
    """Names each piece by its first word, plus one name every piece shares."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = 0
        self.peak = 0

    def predict_entities(self, chunk, labels, threshold):
        with self._lock:
            self._running += 1
            self.peak = max(self.peak, self._running)
        time.sleep(0.002)
        with self._lock:
            self._running -= 1
        return [
            {"text": chunk.split()[0], "label": "Person", "score": 0.9},
            {"text": "Survey", "label": "Concept", "score": 0.8},
        ]


class _PieceClaims:
    """One claim per piece; ``before`` runs first, in the piece's own thread."""

    def __init__(self, before=lambda text: None):
        self._before = before
        self.started: list[str] = []

    def extract(
        self,
        *,
        text,
        entity_hints,
        modality_hint,
        segment_anchor,
        tenant_id,
        source_doc_id,
    ):
        self.started.append(text.split()[0])
        self._before(text)
        return [
            Edge(
                tenant_id=tenant_id,
                source=entity_hints[0],
                target=entity_hints[1],
                relation="studied",
                evidence_span=text[:40],
                segment_id=segment_anchor.segment_id,
                ts_start=segment_anchor.ts_start,
                ts_end=segment_anchor.ts_end,
                modality=segment_anchor.modality,
                source_doc_id=source_doc_id,
            )
        ]


class _PassThroughLinker:
    def link(self, combined):
        return combined


@pytest.fixture
def long_document_stage(monkeypatch):
    """Runs the graph stage over one long document with the real DocExtractor,
    and keeps what the graph store was asked to upsert."""
    monkeypatch.setattr(ingestion, "_lookup_artifact_manager", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_resolve_tenant_llm_config", lambda t, cm: None)
    monkeypatch.setattr(ingestion, "_lookup_face_embed_endpoint", lambda cm: None)
    monkeypatch.setattr(
        ingestion, "_lookup_gliner_endpoint", lambda cm: "http://gliner.test:8080"
    )

    async def _no_backrefs(**kwargs):
        return None

    monkeypatch.setattr(ingestion, "_write_backrefs_to_content", _no_backrefs)
    upserted: list = []

    def _run(*, gliner, claims, **kwargs):
        class PieceDocExtractor(DocExtractor):
            def __init__(self, **init):
                super().__init__(**init)
                self._gliner = gliner

        mgr = _graph_manager_stand_in(backend_resolver=lambda: SimpleNamespace())
        mgr.upsert.side_effect = lambda linked: (
            upserted.append(linked)
            or {
                "nodes_upserted": len(linked.nodes),
                "edges_upserted": len(linked.edges),
                "failed_ids": [],
            }
        )
        return ingestion._extract_graph_per_segment_inner(
            processing_results={
                "document_files": [{"extracted_text": _long_document()}]
            },
            source_doc_id="report",
            tenant_id="acme:acme",
            config_manager=SimpleNamespace(),
            DocExtractor=PieceDocExtractor,
            ClaimExtractor=lambda **init: claims,
            CrossModalLinker=_PassThroughLinker,
            ExtractionResult=ExtractionResult,
            graph_router=SimpleNamespace(_graph_manager_factory=lambda t: mgr),
            **kwargs,
        )

    return SimpleNamespace(run=_run, upserted=upserted)


@pytest.mark.asyncio
async def test_a_long_document_is_extracted_in_concurrent_pieces_in_order(
    long_document_stage,
):
    """Eight pieces of one document are in the claim model at a time and one in
    the name service, and the graph is the one the serial extractor builds from
    the same text."""
    lock = threading.Lock()
    running = 0
    peak = 0
    wave = threading.Barrier(ingestion._KG_CLAIMS_CONCURRENCY)

    def _in_a_full_wave(text):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        wave.wait(timeout=5)
        with lock:
            running -= 1

    claims = _PieceClaims(before=_in_a_full_wave)
    gliner = _PieceGliner()
    finished: list[int] = []
    result = await long_document_stage.run(
        gliner=gliner,
        claims=claims,
        on_progress=lambda: finished.append(1),
    )

    names = [f"Name{i:02d}" for i in range(LONG_DOCUMENT_PIECES)]
    assert peak == ingestion._KG_CLAIMS_CONCURRENCY == 8
    assert gliner.peak == ingestion._KG_NAMES_CONCURRENCY == 1
    assert sorted(claims.started) == names
    # Every piece is reported once by each pass.
    assert len(finished) == 2 * LONG_DOCUMENT_PIECES

    (linked,) = long_document_stage.upserted
    assert [n.name for n in linked.nodes] == [names[0], "Survey", *names[1:]]
    assert [(e.source, e.relation, e.target) for e in linked.edges] == [
        (name, "studied", "Survey") for name in names
    ]
    assert result["claim_segments_failed"] == 0

    serial = DocExtractor(claim_extractor=_PieceClaims())
    serial._gliner = _PieceGliner()
    (record,) = ingestion._iter_segments_for_graph(
        {"document_files": [{"extracted_text": _long_document()}]}, "report"
    )
    expected = serial.extract_from_text(
        record.text, "acme:acme", "report", record.segment_anchor
    )

    def _untimed(items):
        rows = [dataclasses.asdict(item) for item in items]
        return [
            {k: v for k, v in row.items() if k not in ("created_at", "updated_at")}
            for row in rows
        ]

    assert _untimed(linked.nodes) == _untimed(expected.nodes)
    assert _untimed(linked.edges) == _untimed(expected.edges)


@pytest.mark.asyncio
async def test_a_stopped_stage_starts_no_further_piece(long_document_stage):
    """Cancelling the stage ends it after the pieces already in the model: a
    retry that follows does not share the model with the run it replaces."""
    release = threading.Event()
    eight_running = threading.Barrier(ingestion._KG_CLAIMS_CONCURRENCY + 1)
    done = []

    def _hold(text):
        if len(done) == 0 and not release.is_set():
            eight_running.wait(timeout=5)
        release.wait(timeout=5)
        done.append(text.split()[0])

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(ingestion._KG_CLAIMS_CONCURRENCY))
    claims = _PieceClaims(before=_hold)
    stage = asyncio.create_task(
        long_document_stage.run(gliner=_PieceGliner(), claims=claims)
    )
    # The pieces fill the loop's own threads, so the wait needs one of its own.
    with ThreadPoolExecutor(1) as waiter:
        await loop.run_in_executor(waiter, eight_running.wait, 5)
    stage.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stage
    release.set()
    deadline = time.monotonic() + 5
    while len(done) < ingestion._KG_CLAIMS_CONCURRENCY:
        assert time.monotonic() < deadline, f"running pieces never ended: {done}"
        await asyncio.sleep(0.01)
    # Long enough for a surviving loop over the pieces to start many more.
    await asyncio.sleep(0.2)

    first_eight = [f"Name{i:02d}" for i in range(ingestion._KG_CLAIMS_CONCURRENCY)]
    assert sorted(claims.started) == first_eight
    assert sorted(done) == first_eight
    assert long_document_stage.upserted == []


@pytest.mark.asyncio
async def test_a_failed_name_piece_stops_the_pieces_behind_it(long_document_stage):
    """A name-service outage fails the stage on the piece that met it, not
    after every piece of the document has waited out the same outage."""
    sent: list[str] = []

    class _DownGliner:
        def predict_entities(self, chunk, labels, threshold):
            sent.append(chunk.split()[0])
            raise ConnectionError("gliner refused the connection")

    claims = _PieceClaims()
    with pytest.raises(RuntimeError) as failure:
        await long_document_stage.run(gliner=_DownGliner(), claims=claims)

    assert str(failure.value) == (
        "GLiNER prediction failed for chunk 1 of source 'report'"
    )
    assert str(failure.value.__cause__) == "gliner refused the connection"
    assert sent == ["Name00"]
    assert claims.started == []
    assert long_document_stage.upserted == []


def test_a_claim_about_an_unlisted_entity_brings_its_node():
    """Both ends of every stored edge are stored nodes: a name only the claim
    model found becomes one node, anchored where its first claim is."""

    def _claim(source, target, segment):
        return Edge(
            tenant_id="acme:acme",
            source=source,
            target=target,
            relation="contains",
            evidence_span=f"{source} holds {target}",
            segment_id=segment,
            ts_start=1.0,
            ts_end=2.0,
            modality=TRANSCRIPT_MODALITY,
            source_doc_id="clip",
        )

    known = Node(tenant_id="acme:acme", name="Bear Grylls", mentions=[], label="Person")
    extraction = ExtractionResult(
        source_doc_id="clip",
        nodes=[known],
        edges=[
            _claim("bear grylls", "Fire", "seg_0"),
            _claim("fire", "Dry Wood", "seg_1"),
        ],
    )

    added = ingestion._add_claimed_entities(extraction)

    assert added == extraction.nodes[1:]
    assert extraction.nodes[0] is known
    assert [
        (
            n.name,
            n.node_id,
            n.label,
            [(m.segment_id, m.evidence_span) for m in n.mentions],
        )
        for n in extraction.nodes[1:]
    ] == [
        ("Fire", "fire", "Concept", [("seg_0", "bear grylls holds Fire")]),
        ("Dry Wood", "dry_wood", "Concept", [("seg_1", "fire holds Dry Wood")]),
    ]
    assert {e.source_node_id for e in extraction.edges} | {
        e.target_node_id for e in extraction.edges
    } <= {n.node_id for n in extraction.nodes}


def test_a_claimed_entity_is_linked_on_every_segment_a_claim_names_it_in():
    """The entity a claim brought joins each segment holding one of its
    claims, once; a name the name pass found keeps the links it had."""

    def _claim(source, target, segment):
        return Edge(
            tenant_id="acme:acme",
            source=source,
            target=target,
            relation="lit",
            evidence_span=f"{source} lit {target}",
            segment_id=segment,
            ts_start=0.0,
            ts_end=1.0,
            modality=TRANSCRIPT_MODALITY,
            source_doc_id="clip",
        )

    extraction = ExtractionResult(
        source_doc_id="clip",
        nodes=[Node(tenant_id="acme:acme", name="Bear Grylls", mentions=[])],
        edges=[
            _claim("Bear Grylls", "Fire", "0"),
            _claim("Bear Grylls", "Fire", "1"),
            _claim("Fire", "Dry Wood", "1"),
        ],
    )
    backrefs = {
        "0": {"entity_ids": ["bear_grylls"], "relation_ids": ["r"], "claim_ids": ["r"]}
    }

    ingestion._link_claimed_entities(extraction, backrefs)

    assert [node.node_id for node in extraction.nodes] == [
        "bear_grylls",
        "fire",
        "dry_wood",
    ]
    assert backrefs == {
        "0": {
            "entity_ids": ["bear_grylls", "fire"],
            "relation_ids": ["r"],
            "claim_ids": ["r"],
        },
        "1": {"entity_ids": ["fire", "dry_wood"], "relation_ids": [], "claim_ids": []},
    }
