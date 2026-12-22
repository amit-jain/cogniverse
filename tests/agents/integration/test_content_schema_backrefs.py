"""Content-schema back-ref integration: KG IDs landing on content docs.

After per-segment KG extraction, ``_extract_graph_per_segment`` PATCHes
``entity_ids`` / ``relation_ids`` / ``claim_ids`` onto the corresponding
content documents in Vespa. This file locks the following:

- ``entity_ids`` on a known frame doc sort byte-equal to the golden.
- ``relation_ids`` byte-equal to the SHA1-16 prefixes computed from
  ``Edge.edge_id`` against the deterministic inputs.
- ``claim_ids == relation_ids`` (every relation IS a claim).
- Each modality's content document (video chunk, document piece, audio
  transcript window) carries ``entity_ids`` byte-equal to the
  per-modality golden; a code chunk carries none, code ingests yielding
  no graph segments.
- YQL join ``entity_ids contains "marie_curie"`` returns the locked
  doc_id set, sorted.

Each extraction is handed the results shape the ingest builds for its
content: a video's chunks and transcript, a document file's text, an audio
file's transcript, with the windows the embedding stage reports.

Tests run against the project-wide shared_memory_vespa container and a
the cluster's text embedder.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import requests

from cogniverse_agents.graph.graph_manager import GraphManager
from cogniverse_agents.graph.graph_schema import Edge, normalize_name
from cogniverse_foundation.config.text_embedding import text_embedder
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    WINDOW_CHARACTERS,
    fed_window,
)
from cogniverse_runtime.ingestion.processors.single_vector_processor import (
    VideoSegment,
)
from tests.utils.vespa_test_helpers import schema_full_name, shipped_profile

logger = logging.getLogger(__name__)

GOLDEN_DIR = Path(__file__).parent / "goldens"
RECORD_GOLDEN = os.environ.get("RECORD_GOLDEN") == "1"


# --------------------------------------------------------------------- #
# Golden-file harness                                                   #
# --------------------------------------------------------------------- #


def assert_golden(actual, name: str):
    path = GOLDEN_DIR / name
    actual_json = json.dumps(actual, indent=2, sort_keys=True, default=str)
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual_json + "\n")
        return
    expected = path.read_text().rstrip("\n")
    assert actual_json == expected, (
        f"Golden {name} mismatch.\n"
        f"--- expected ---\n{expected}\n--- actual ---\n{actual_json}"
    )


# --------------------------------------------------------------------- #
# Availability probes for the file-level skip                           #
# --------------------------------------------------------------------- #


def _vespa_running() -> bool:
    """Probe whether the docker daemon is up so the shared-vespa fixture
    can spawn a container, OR whether an existing shared Vespa is already
    reachable on its default config-API port (the in-cluster Vespa exposed
    via k3d serverlb).
    """
    # 1. Try the docker socket directly — that's what the shared_memory_vespa
    #    fixture uses to spin up its container.
    import subprocess

    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    # 2. Fall back to a live Vespa on the default config port — k3d exposes
    #    cogniverse-vespa at localhost:19071 in dev environments.
    try:
        resp = requests.get("http://localhost:19071/ApplicationStatus", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _text_embedder_url_from_env() -> Optional[str]:
    raw = os.environ.get("INFERENCE_SERVICE_URLS")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    url = parsed.get("vllm_omni_embed")
    if not url:
        return None
    try:
        resp = requests.get(f"{url.rstrip('/')}/health", timeout=2)
        if resp.status_code == 200:
            return url
    except requests.RequestException:
        return None
    return None


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _vespa_running(),
        reason=(
            "Content-schema back-ref tests need a Vespa container the suite "
            "can spin up — Docker is unavailable in this environment."
        ),
    ),
]


# --------------------------------------------------------------------- #
# Marie Curie shared fixture                                            #
# --------------------------------------------------------------------- #

# The module's own tenant: test_per_segment_kg_provenance pins the whole graph
# of the tenant "test" on the same session Vespa.
TENANT_ID = "content_backrefs"
VIDEO_ID = "marie_curie_30s"
GRAPH_BASE_SCHEMA = "knowledge_graph"
GRAPH_TENANT_SCHEMA = schema_full_name(GRAPH_BASE_SCHEMA, TENANT_ID)

CONTENT_BASE_FRAME = "video_embeddinggemma2_sv_chunk_30s"
CONTENT_TENANT_FRAME = schema_full_name(CONTENT_BASE_FRAME, TENANT_ID)

# The content doc this test PATCHes: the fourth chunk of the video, where the
# sentence is spoken.
FRAME_DOC_ID = f"{VIDEO_ID}_seg_3"
CHUNK_SPANS = [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 18.5)]

TRANSCRIPT_TEXT = "Marie Curie discovered radium in 1898 at the Sorbonne."


# --------------------------------------------------------------------- #
# Per-modality seed-document field map                                  #
# --------------------------------------------------------------------- #
#
# Each schema declares a different set of required-ish fields. The
# per-modality parametrized test deploys one schema at a time and seeds
# a placeholder document the back-ref PATCH can target. We populate
# ONLY fields the target schema declares — feeding ``video_id`` into
# ``document_text`` (which has no such field) returns HTTP 400. The
# universal back-ref arrays (``entity_ids`` / ``relation_ids`` /
# ``claim_ids``) are added by the seed helper itself; this map covers
# everything else.
_MODALITY_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "video_frame": {
        "video_id": VIDEO_ID,
        "video_title": "Marie Curie 30s",
        "segment_id": 3,
        "start_time": 12.0,
        "end_time": 18.5,
        "segment_description": "",
        "audio_transcript": TRANSCRIPT_TEXT,
    },
    "video_chunk": {
        "video_id": VIDEO_ID,
        "video_title": "Marie Curie 30s",
        "segment_id": 3,
        "start_time": 12.0,
        "end_time": 18.5,
        "audio_transcript": TRANSCRIPT_TEXT,
    },
    "document": {
        "document_id": VIDEO_ID,
        "document_title": "Marie Curie 30s",
        "document_type": "transcript",
        "document_path": f"/tmp/{VIDEO_ID}.txt",
        "page_count": 1,
        "full_text": TRANSCRIPT_TEXT,
        "section_headings": "",
    },
    "code": {
        "code_id": VIDEO_ID,
        "file_path": f"/tmp/{VIDEO_ID}.py",
        "chunk_name": "marie_curie_chunk",
        "chunk_type": "function",
        "language": "python",
        "signature": "def marie_curie() -> None",
        "line_start": 1,
        "line_end": 10,
        "source_code": TRANSCRIPT_TEXT,
    },
    "audio": {
        "audio_id": VIDEO_ID,
        "audio_title": "Marie Curie 30s",
        "audio_transcript": TRANSCRIPT_TEXT,
        "audio_path": f"/tmp/{VIDEO_ID}.wav",
        "audio_duration": 30.0,
        "audio_language": "en",
    },
}


# Hand-curated SPO claims the ClaimExtractor is expected to produce for
# the Marie Curie transcript. Confidences are locked at 0.92, 0.88, and
# 0.87 — same values used in goldens/test_per_segment_kg_provenance.
_EXPECTED_CLAIMS = [
    {
        "subject": "Marie Curie",
        "predicate": "discovered",
        "object": "radium",
        "evidence_span": TRANSCRIPT_TEXT,
        "confidence": 0.92,
    },
    {
        "subject": "Marie Curie",
        "predicate": "worked_at",
        "object": "Sorbonne",
        "evidence_span": TRANSCRIPT_TEXT,
        "confidence": 0.88,
    },
    {
        "subject": "Marie Curie",
        "predicate": "discovered_in",
        "object": "1898",
        "evidence_span": TRANSCRIPT_TEXT,
        "confidence": 0.87,
    },
]


def _edge_id_for(subject: str, predicate: str, obj: str) -> str:
    """Compute the SHA1-16 ``edge_id`` the runtime would produce."""
    edge = Edge(
        tenant_id=TENANT_ID,
        source=subject,
        target=obj,
        relation=predicate,
        evidence_span=TRANSCRIPT_TEXT,
        segment_id="3",
        ts_start=12.0,
        ts_end=18.5,
        modality="transcript",
        provenance="EXTRACTED",
        source_doc_id=VIDEO_ID,
        confidence=0.0,
    )
    return edge.edge_id


# --------------------------------------------------------------------- #
# Deterministic ClaimExtractor stub for the back-ref fixtures            #
# --------------------------------------------------------------------- #


class _DeterministicClaimExtractor:
    """A drop-in for ClaimExtractor that returns hand-curated edges.

    The full DSPy/RLM ClaimExtractor is exercised by
    ``test_claim_extractor_dspy.py``. For the back-ref test we need the
    edge IDs PATCHed onto content docs to be deterministic so the
    golden can pin them — using the real extractor here would couple
    this test to LLM endpoint availability and drift.
    """

    def extract(
        self,
        *,
        text: str,
        entity_hints: List[str],
        modality_hint: str,
        segment_anchor,
        tenant_id: str,
        source_doc_id: str,
    ) -> List[Edge]:
        if text.strip() != TRANSCRIPT_TEXT.strip():
            return []
        return [
            Edge(
                tenant_id=tenant_id,
                source=claim["subject"],
                target=claim["object"],
                relation=claim["predicate"],
                evidence_span=claim["evidence_span"],
                segment_id=segment_anchor.segment_id,
                ts_start=segment_anchor.ts_start,
                ts_end=segment_anchor.ts_end,
                modality=segment_anchor.modality,
                provenance="EXTRACTED",
                source_doc_id=source_doc_id,
                confidence=claim["confidence"],
            )
            for claim in _EXPECTED_CLAIMS
        ]


# --------------------------------------------------------------------- #
# Text embedder fixture                                                  #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def text_embedder_url(request):
    """The cluster's text embedder. An explicit ``INFERENCE_SERVICE_URLS``
    vllm_omni_embed URL takes precedence when set so CI can point at a
    pre-deployed pod."""
    env_url = _text_embedder_url_from_env()
    if env_url:
        return env_url
    return request.getfixturevalue("served_text_embedder").url


# --------------------------------------------------------------------- #
# Schema-deploy fixture                                                 #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def content_backref_env(shared_memory_vespa, text_embedder_url, gliner_url):
    """Deploy the KG schema + the content frame schema, wire factories.

    Returns a dict with everything the back-ref tests need:
    - ``http_port``: shared_vespa data port
    - ``base_url``: ``f"http://localhost:{http_port}"``
    - ``graph_schema``: tenant-scoped KG schema name
    - ``content_frame_schema``: tenant-scoped video frame schema name
    """
    from tests.utils.vespa_test_helpers import deploy_tenant_schema  # noqa: PLC0415

    http_port = shared_memory_vespa["http_port"]
    base_url = f"http://localhost:{http_port}"

    deploy_tenant_schema(
        shared_memory_vespa,
        tenant_id=TENANT_ID,
        base_schema_name=GRAPH_BASE_SCHEMA,
        config_manager=shared_memory_vespa["config_manager"],
    )
    deploy_tenant_schema(
        shared_memory_vespa,
        tenant_id=TENANT_ID,
        base_schema_name=CONTENT_BASE_FRAME,
        config_manager=shared_memory_vespa["config_manager"],
    )

    # The runtime reads ``VESPA_URL`` to decide where to PATCH back-refs.
    prior_vespa_url = os.environ.get("VESPA_URL")
    prior_inference_urls = os.environ.get("INFERENCE_SERVICE_URLS")
    os.environ["VESPA_URL"] = base_url
    inference_urls = json.loads(prior_inference_urls or "{}")
    inference_urls["vllm_omni_embed"] = text_embedder_url
    inference_urls["gliner"] = gliner_url
    os.environ["INFERENCE_SERVICE_URLS"] = json.dumps(inference_urls)

    # Wire a GraphManager factory into the graph router so the ingestion
    # path can resolve a per-tenant manager.
    from cogniverse_core.registries.backend_registry import (
        BackendRegistry,  # noqa: PLC0415
    )
    from cogniverse_core.schemas.filesystem_loader import (
        FilesystemSchemaLoader,  # noqa: PLC0415
    )
    from cogniverse_foundation.config.manager import ConfigManager  # noqa: PLC0415
    from cogniverse_foundation.config.unified_config import (
        SystemConfig,  # noqa: PLC0415
    )
    from cogniverse_runtime.routers import graph as graph_router  # noqa: PLC0415
    from cogniverse_vespa.config.config_store import VespaConfigStore  # noqa: PLC0415

    BackendRegistry._backend_instances.clear()
    config_store = VespaConfigStore(
        backend_url="http://localhost", backend_port=http_port
    )
    cm = ConfigManager(store=config_store)
    # Empty telemetry endpoints so _lookup_artifact_manager returns None
    # (no Phoenix init) — the ClaimExtractor here is stubbed anyway.
    cm.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            telemetry_url="",
            telemetry_collector_endpoint="",
            inference_service_urls=inference_urls,
        )
    )
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))

    def _factory(tenant_id: str) -> GraphManager:
        backend = BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id=tenant_id,
            config={
                "backend": {
                    "url": "http://localhost",
                    "config_port": shared_memory_vespa["config_port"],
                    "port": http_port,
                }
            },
            config_manager=cm,
            schema_loader=schema_loader,
        )
        return GraphManager(
            backend_resolver=lambda: backend,
            tenant_id=tenant_id,
            schema_name=schema_full_name(GRAPH_BASE_SCHEMA, tenant_id),
            embedder=text_embedder(cm.get_system_config()),
        )

    prior_factory = graph_router._graph_manager_factory
    graph_router.set_graph_manager_factory(_factory)

    yield {
        "http_port": http_port,
        "base_url": base_url,
        "graph_schema": GRAPH_TENANT_SCHEMA,
        "content_frame_schema": CONTENT_TENANT_FRAME,
        "config_manager": cm,
        "schema_loader": schema_loader,
        "config_port": shared_memory_vespa["config_port"],
    }

    graph_router._graph_manager_factory = prior_factory
    if prior_vespa_url is None:
        os.environ.pop("VESPA_URL", None)
    else:
        os.environ["VESPA_URL"] = prior_vespa_url
    if prior_inference_urls is None:
        os.environ.pop("INFERENCE_SERVICE_URLS", None)
    else:
        os.environ["INFERENCE_SERVICE_URLS"] = prior_inference_urls
    BackendRegistry._backend_instances.clear()


# --------------------------------------------------------------------- #
# Helpers — feed empty content docs, build processing_results, ingest    #
# --------------------------------------------------------------------- #


def _content_doc_url(base_url: str, schema: str, doc_id: str) -> str:
    # Content docs live under the ``content`` namespace (the embedding feed
    # writes ``id:content:<schema>::<id>``; see cogniverse_vespa
    # ingestion_client/backend). The runtime back-ref PATCH targets
    # ``/document/v1/content/<schema>/docid/<id>`` — seed + read here under
    # the same namespace so the PATCH lands on the doc the test inspects.
    return f"{base_url}/document/v1/content/{schema}/docid/{doc_id}"


def _feed_empty_content_doc(
    base_url: str,
    schema: str,
    doc_id: str,
    modality: str = "video_frame",
    extra_fields: Optional[Dict[str, Any]] = None,
) -> None:
    """Create a placeholder content document the back-ref PATCH can target.

    Vespa partial updates against a missing doc would 404 without
    ``?create=true``; the runtime PATCH doesn't pass that flag, so we
    pre-create the doc with empty back-ref arrays.

    ``modality`` selects which entry of ``_MODALITY_FIELD_MAP`` we use
    to populate non-back-ref fields. Feeding fields the target schema
    doesn't declare returns HTTP 400 from Vespa, so each modality has
    its own field set.
    """
    if modality not in _MODALITY_FIELD_MAP:
        raise KeyError(
            f"unknown modality {modality!r}; expected one of "
            f"{sorted(_MODALITY_FIELD_MAP)}"
        )
    fields: Dict[str, Any] = dict(_MODALITY_FIELD_MAP[modality])
    fields.update(
        {
            "entity_ids": [],
            "relation_ids": [],
            "claim_ids": [],
        }
    )
    if extra_fields:
        fields.update(extra_fields)

    resp = requests.post(
        _content_doc_url(base_url, schema, doc_id),
        json={"fields": fields},
        timeout=10,
    )
    assert resp.status_code in (200, 201), (
        f"failed to seed content doc {doc_id}: {resp.status_code} {resp.text[:500]}"
    )


def _get_content_doc(base_url: str, schema: str, doc_id: str) -> Optional[Dict]:
    for _ in range(20):
        try:
            resp = requests.get(_content_doc_url(base_url, schema, doc_id), timeout=5)
            if resp.status_code == 200:
                return resp.json()
        except requests.RequestException:
            pass
        time.sleep(1)
    return None


_SPOKEN = {"start": 12.0, "end": 18.5, "text": TRANSCRIPT_TEXT}


def _video_results(*, schema: str, video_id: str = VIDEO_ID) -> Dict[str, Any]:
    """What a chunk-profile ingest of ``video_id`` hands the graph stage: its
    chunks as the segmentation step serializes them, the Whisper transcript,
    and the schema the worker stamps."""
    return {
        "single_vector_processing": {
            "segments": [
                VideoSegment(
                    segment_id=index,
                    start_time=start,
                    end_time=end,
                    transcript_segments=[],
                ).to_dict()
                for index, (start, end) in enumerate(CHUNK_SPANS)
            ]
        },
        "transcript": {"full_text": TRANSCRIPT_TEXT, "segments": [_SPOKEN]},
        "video_id": video_id,
        "__schema_name__": schema,
    }


def _one_window(content_id: str) -> Dict[str, Any]:
    """The embedding stage's report of one text window over the transcript
    text, ``<content_id>_<content_id>_w0000``."""
    return {
        "metadata": {
            "window_unit": WINDOW_CHARACTERS,
            "windows": [
                fed_window(
                    f"{content_id}_{content_id}_w0000",
                    content_id,
                    0,
                    len(TRANSCRIPT_TEXT),
                )
            ],
        }
    }


def _modality_results(label: str, content_id: str, schema: str) -> Dict[str, Any]:
    """The results an ingest of ``content_id`` builds for a modality."""
    stamps = {"video_id": content_id, "__schema_name__": schema}
    if label == "video_chunk":
        return _video_results(schema=schema, video_id=content_id)
    if label == "document":
        return {
            "document_files": [
                {"document_id": content_id, "extracted_text": TRANSCRIPT_TEXT}
            ],
            "embeddings": _one_window(content_id),
            **stamps,
        }
    if label == "audio":
        return {
            "audio_files": [{"audio_id": content_id}],
            "transcript": {"full_text": TRANSCRIPT_TEXT, "segments": [_SPOKEN]},
            "embeddings": _one_window(content_id),
            **stamps,
        }
    return {
        "code_files": [
            {"document_id": f"{content_id}_marie_curie_1", "extracted_text": "x = 1"}
        ],
        **stamps,
    }


_MODALITY_DOC_IDS = {
    "video_chunk": "{content_id}_seg_3",
    "document": "{content_id}_{content_id}_w0000",
    "audio": "{content_id}_{content_id}_w0000",
    "code": "{content_id}_marie_curie_1",
}


async def _run_extract(
    processing_results: Dict[str, Any],
    config_manager: Any,
    source_doc_id: str = VIDEO_ID,
) -> Dict[str, Any]:
    """Invoke ``_extract_graph_per_segment`` with a deterministic ClaimExtractor.

    Monkey-patches ``ClaimExtractor`` inside the routers module so the
    SPO edges PATCHed onto content docs are deterministic — see the
    docstring on ``_DeterministicClaimExtractor``.
    """
    import cogniverse_runtime.routers.ingestion as ingestion_router  # noqa: PLC0415
    from cogniverse_agents.graph import claim_extractor as ce_module  # noqa: PLC0415

    real_cls = ce_module.ClaimExtractor

    class _StubFactory:
        def __init__(self, *_, **__):
            pass

        def extract(self, **kwargs):
            return _DeterministicClaimExtractor().extract(**kwargs)

    ce_module.ClaimExtractor = _StubFactory
    try:
        result = await ingestion_router._extract_graph_per_segment(
            processing_results=processing_results,
            source_doc_id=source_doc_id,
            tenant_id=TENANT_ID,
            config_manager=config_manager,
        )
    finally:
        ce_module.ClaimExtractor = real_cls
    return result


# --------------------------------------------------------------------- #
# entity_ids on the seg_3 frame doc, sorted                              #
# --------------------------------------------------------------------- #


class TestContentBackrefsEntityIds:
    """``entity_ids`` on the seg_3 video frame doc is byte-equal."""

    def test_entity_ids_byte_equal(self, content_backref_env):
        env = content_backref_env
        _feed_empty_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )

        asyncio.run(
            _run_extract(
                _video_results(schema=env["content_frame_schema"]),
                env["config_manager"],
            )
        )

        doc = _get_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )
        assert doc is not None, f"frame doc {FRAME_DOC_ID} not retrievable after PATCH"
        entity_ids = sorted(doc.get("fields", {}).get("entity_ids", []))
        assert_golden(entity_ids, "content_backrefs_entity_ids.json")


# --------------------------------------------------------------------- #
# relation_ids equal to the deterministic SHA1-16 prefixes               #
# --------------------------------------------------------------------- #


class TestContentBackrefsRelationIds:
    """``relation_ids`` byte-equal to ``[edge_id(...), edge_id(...), ...]``.

    Each value is the SHA1-16 prefix of the normalized triple — the
    ``Edge.edge_id`` property's contract. The list is sorted before
    asserting so insertion order from the dict doesn't leak into the
    golden.
    """

    def test_relation_ids_byte_equal(self, content_backref_env):
        env = content_backref_env
        _feed_empty_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )

        asyncio.run(
            _run_extract(
                _video_results(schema=env["content_frame_schema"]),
                env["config_manager"],
            )
        )

        doc = _get_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )
        assert doc is not None
        relation_ids = sorted(doc.get("fields", {}).get("relation_ids", []))

        expected_sorted = sorted(
            _edge_id_for(c["subject"], c["predicate"], c["object"])
            for c in _EXPECTED_CLAIMS
        )
        assert len(relation_ids) == 3, (
            f"expected 3 relation_ids, got {len(relation_ids)}: {relation_ids}"
        )
        assert relation_ids == expected_sorted, (
            f"runtime relation_ids {relation_ids} != computed edge_ids "
            f"{expected_sorted}"
        )
        assert_golden(relation_ids, "content_backrefs_relation_ids.json")


# --------------------------------------------------------------------- #
# claim_ids == relation_ids                                              #
# --------------------------------------------------------------------- #


class TestContentBackrefsClaimIdsEqualRelationIds:
    """Every relation IS a claim — exact list equality including order."""

    def test_claim_ids_equal_relation_ids(self, content_backref_env):
        env = content_backref_env
        _feed_empty_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )

        asyncio.run(
            _run_extract(
                _video_results(schema=env["content_frame_schema"]),
                env["config_manager"],
            )
        )

        doc = _get_content_doc(
            env["base_url"], env["content_frame_schema"], FRAME_DOC_ID
        )
        assert doc is not None
        fields = doc.get("fields", {})
        relation_ids = fields.get("relation_ids", [])
        claim_ids = fields.get("claim_ids", [])
        assert claim_ids == relation_ids, (
            f"claim_ids and relation_ids must be identical (including order); "
            f"got claim_ids={claim_ids} relation_ids={relation_ids}"
        )


# --------------------------------------------------------------------- #
# Per-modality coverage                                                  #
# --------------------------------------------------------------------- #


_MODALITY_FIXTURES = [
    pytest.param(
        "video_chunk",
        shipped_profile(
            profile_type="video",
            embedding_type="single_vector",
            model_loader="embeddinggemma2",
            modalities=("video", "audio"),
        ).schema_name,
        "content_backrefs_video_chunk.json",
        id="video_chunk",
    ),
    pytest.param(
        "document",
        "document_text",
        "content_backrefs_document.json",
        id="document",
    ),
    pytest.param(
        "code",
        "code_lateon_mv",
        "content_backrefs_code.json",
        id="code",
    ),
    pytest.param(
        "audio",
        "audio_content",
        "content_backrefs_audio.json",
        id="audio",
    ),
]


class TestContentBackrefsPerModalityCoverage:
    """``entity_ids`` populated on each modality's content document.

    Spec: ingest one fixture per modality and lock the resulting
    document's ``entity_ids`` array against the per-modality golden.
    We deliberately do NOT lock the full document dict here — Vespa
    Document v1 reads include attribute fields whose presence depends
    on the deployed schema variant; the contract under test is the
    KG back-refs subset.
    """

    @pytest.mark.parametrize("modality_label,base_schema,golden", _MODALITY_FIXTURES)
    def test_modality_entity_ids_byte_equal(
        self, content_backref_env, modality_label, base_schema, golden
    ):
        env = content_backref_env

        from tests.utils.vespa_test_helpers import (  # noqa: PLC0415
            deploy_tenant_schema,
        )

        deploy_tenant_schema(
            {
                "http_port": env["http_port"],
                "config_port": env["config_port"],
            },
            tenant_id=TENANT_ID,
            base_schema_name=base_schema,
            config_manager=env["config_manager"],
        )

        tenant_schema = schema_full_name(base_schema, TENANT_ID)
        content_id = f"{VIDEO_ID}_{modality_label}"
        doc_id = _MODALITY_DOC_IDS[modality_label].format(content_id=content_id)

        # Seed the placeholder with ONLY fields the per-modality schema
        # declares (see ``_MODALITY_FIELD_MAP``). Feeding e.g.
        # ``video_id`` into ``document_text`` returns HTTP 400. The
        # back-ref PATCH only touches the array fields.
        _feed_empty_content_doc(
            env["base_url"],
            tenant_schema,
            doc_id,
            modality=modality_label,
        )

        asyncio.run(
            _run_extract(
                _modality_results(modality_label, content_id, tenant_schema),
                env["config_manager"],
                source_doc_id=content_id,
            )
        )

        doc = _get_content_doc(env["base_url"], tenant_schema, doc_id)
        assert doc is not None, (
            f"{modality_label} doc {doc_id} not retrievable after PATCH"
        )
        entity_ids = sorted(doc.get("fields", {}).get("entity_ids", []))
        assert_golden(entity_ids, golden)


# --------------------------------------------------------------------- #
# YQL join correctness: entity_ids contains "marie_curie"                #
# --------------------------------------------------------------------- #


class TestContentBackrefsYqlJoin:
    """``select * from sources <frame_schema> where entity_ids contains
    "marie_curie"`` over this test's two videos returns the locked set of
    doc_ids (sorted)."""

    def test_yql_join_returns_locked_doc_ids(self, content_backref_env):
        env = content_backref_env

        # The chunk the sentence is spoken in, in two videos, both carrying
        # the marie_curie entity back-ref; the YQL join must surface both.
        videos = ["marie_curie_join_30s", "marie_curie_join_60s"]
        doc_id_primary, doc_id_secondary = (f"{video}_seg_3" for video in videos)

        for video_id in videos:
            _feed_empty_content_doc(
                env["base_url"],
                env["content_frame_schema"],
                f"{video_id}_seg_3",
                extra_fields={"video_id": video_id},
            )
            asyncio.run(
                _run_extract(
                    _video_results(
                        schema=env["content_frame_schema"], video_id=video_id
                    ),
                    env["config_manager"],
                    source_doc_id=video_id,
                )
            )

        # Vespa needs a beat between feed/PATCH and visibility on a
        # YQL search; the shared container's indexer is async.
        time.sleep(2)

        # ``select *`` makes Vespa surface the full document summary
        # (including ``documentid``) on each hit. Selecting an explicit
        # field list with a non-existent ``doc_id`` column suppresses
        # the summary fetch and the hit's top-level ``id`` collapses to
        # the internal ``index:...`` identifier.
        yql = (
            f"select * from sources {env['content_frame_schema']} where "
            f'entity_ids contains "{normalize_name("Marie Curie")}" and ('
            + " or ".join(f'video_id contains "{video}"' for video in videos)
            + ")"
        )
        resp = requests.post(
            f"{env['base_url']}/search/",
            json={"yql": yql, "hits": 100},
            timeout=15,
        )
        assert resp.status_code == 200, (
            f"YQL query failed: {resp.status_code} {resp.text[:500]}"
        )
        data = resp.json()
        hits = (data.get("root") or {}).get("children") or []
        # Each hit's top-level ``id`` is the Vespa document id of the
        # form ``id:<namespace>:<doctype>::<user_doc_id>``. The suffix
        # after ``::`` is the user-facing doc_id we seeded.
        doc_ids = []
        for h in hits:
            raw_id = h.get("id") or ""
            if "::" not in raw_id:
                continue
            doc_ids.append(raw_id.split("::")[-1])
        doc_ids = sorted(d for d in doc_ids if d)

        assert doc_id_primary in doc_ids, (
            f"YQL join missed primary doc {doc_id_primary}; got {doc_ids} "
            f"(raw hits: {[h.get('id') for h in hits]})"
        )
        assert doc_id_secondary in doc_ids, (
            f"YQL join missed secondary doc {doc_id_secondary}; got {doc_ids} "
            f"(raw hits: {[h.get('id') for h in hits]})"
        )
        assert_golden(doc_ids, "content_backrefs_yql_join.json")


# --------------------------------------------------------------------- #
# A keyframe's transcript and description land on its one document       #
# --------------------------------------------------------------------- #


def _graph_edges(base_url: str, source_doc_id: str) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{base_url}/search/",
        params={"yql": f"select * from {GRAPH_TENANT_SCHEMA} where true", "hits": 400},
        timeout=15,
    )
    resp.raise_for_status()
    return [
        child["fields"]
        for child in resp.json()["root"].get("children", [])
        if child["fields"].get("doc_type") == "edge"
        and child["fields"].get("source_doc_id") == source_doc_id
    ]


class TestKeyframeBackrefsLandOnOneDocument:
    """A frame profile anchors a keyframe's transcript at the keyframe's index
    and its description at ``frame_<frame number>``: both are the content
    document ``<video_id>_seg_<index>``, which receives the ids of both. The
    first keyframe's frame number is the second keyframe's index, and the
    first keyframe's document receives none of the second's ids."""

    def test_transcript_and_description_ids_land_together(self, content_backref_env):
        env = content_backref_env
        schema = env["content_frame_schema"]
        video_id = "marie_curie_keyframes"
        doc_ids = [f"{video_id}_seg_0", f"{video_id}_seg_1"]
        for doc_id in doc_ids:
            _feed_empty_content_doc(env["base_url"], schema, doc_id, "video_chunk")

        asyncio.run(
            _run_extract(
                {
                    "keyframes": {
                        "keyframes": [
                            {"frame_number": 1, "timestamp": 0.0},
                            {"frame_number": 2, "timestamp": 12.0},
                        ]
                    },
                    "transcript": {
                        "segments": [
                            {"start": 12.0, "end": 12.8, "text": TRANSCRIPT_TEXT}
                        ]
                    },
                    "descriptions": {
                        "descriptions": {"2": "A woman holds a glass vial of radium."}
                    },
                    "video_id": video_id,
                    "__schema_name__": schema,
                },
                env["config_manager"],
                source_doc_id=video_id,
            )
        )

        first, second = (
            _get_content_doc(env["base_url"], schema, doc_id)["fields"]
            for doc_id in doc_ids
        )
        # Vespa returns no field for an empty array.
        assert (
            first.get("entity_ids"),
            first.get("relation_ids"),
            first.get("claim_ids"),
        ) == (None, None, None)
        # The transcript's names, then the description's: one "radium".
        assert second["entity_ids"] == [
            "marie_curie",
            "radium",
            "1898",
            "sorbonne",
            "a_woman",
        ]

        claims = sorted(
            Edge(
                tenant_id=TENANT_ID,
                source=claim["subject"],
                target=claim["object"],
                relation=claim["predicate"],
                evidence_span=TRANSCRIPT_TEXT,
                segment_id="1",
                ts_start=12.0,
                ts_end=12.8,
                modality="transcript",
                provenance="EXTRACTED",
                source_doc_id=video_id,
                confidence=claim["confidence"],
            ).edge_id
            for claim in _EXPECTED_CLAIMS
        )
        anchored = sorted(
            edge["doc_id"].rsplit("_", 1)[1]
            for edge in _graph_edges(env["base_url"], video_id)
            if edge["segment_id"] in ("1", "frame_2")
        )
        assert sorted(second["relation_ids"]) == anchored
        assert sorted(set(anchored) & set(claims)) == claims
        assert second["claim_ids"] == second["relation_ids"]
