"""Content back-ref writes surface missing target docs instead of no-op'ing.

Vespa answers an update with ``create=false`` on an ABSENT document with a
plain 200 no-op — so a drifted video_id/segment derivation silently dropped
every entity/relation/claim back-ref with nothing in the logs. The writer must
check the target exists and WARN when it doesn't, while still writing the
others.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from cogniverse_runtime.ingestion.processors.embedding_generator import (
    WINDOW_CHARACTERS,
    WINDOW_SECONDS,
    fed_window,
)
from cogniverse_runtime.ingestion.processors.single_vector_processor import (
    VideoSegment,
)
from cogniverse_runtime.routers.ingestion import _write_backrefs_to_content

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


SCHEMA = "video_embeddinggemma2_sv_chunk_30s_acme_acme"


def _chunk_results(count: int) -> dict:
    """What a chunk-profile ingest of the video ``vid`` hands the back-ref
    writer: its 30 s chunks, as the segmentation step serializes them, and
    the schema the worker stamps."""
    return {
        "__schema_name__": SCHEMA,
        "video_id": "vid",
        "single_vector_processing": {
            "segments": [
                VideoSegment(
                    segment_id=index,
                    start_time=30.0 * index,
                    end_time=30.0 * (index + 1),
                    transcript_segments=[],
                ).to_dict()
                for index in range(count)
            ]
        },
    }


def _config_manager():
    cm = MagicMock()
    cm.get_system_config.return_value = MagicMock(
        backend_url="http://localhost", backend_port=1
    )
    return cm


@pytest.mark.asyncio
async def test_missing_target_warns_and_others_still_write(caplog):
    backend = MagicMock()
    backend.get_document_fields.side_effect = lambda doc_id, **k: (
        {} if doc_id.endswith("seg_0") else None
    )

    backrefs = {
        "0": {"entity_ids": ["e1"], "relation_ids": [], "claim_ids": []},
        "1": {"entity_ids": ["e2"], "relation_ids": ["r1"], "claim_ids": []},
    }
    processing_results = _chunk_results(2)

    with caplog.at_level(logging.WARNING):
        await _write_backrefs_to_content(
            backrefs_by_segment=backrefs,
            processing_results=processing_results,
            source_doc_id="vid",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={},
        )

    # The existing doc got its back-refs...
    update_ids = [c.args[0] for c in backend.update_document_fields.call_args_list]
    assert update_ids == ["vid_seg_0"]
    kwargs = backend.update_document_fields.call_args_list[0]
    assert kwargs.args[1]["entity_ids"] == ["e1"]
    assert kwargs.kwargs["namespace"] == "content"

    # ...and the missing one was WARNED about, not silently no-op'd.
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        f"Content back-ref target missing: {SCHEMA}/vid_seg_1 — "
        "entity/relation/claim ids dropped"
    ]


@pytest.mark.asyncio
async def test_all_targets_present_writes_all_without_warnings(caplog):
    backend = MagicMock()
    backend.get_document_fields.return_value = {}

    backrefs = {"0": {"entity_ids": ["e1"], "relation_ids": [], "claim_ids": []}}
    processing_results = _chunk_results(1)

    with caplog.at_level(logging.WARNING):
        await _write_backrefs_to_content(
            backrefs_by_segment=backrefs,
            processing_results=processing_results,
            source_doc_id="vid",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={},
        )

    backend.update_document_fields.assert_called_once()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


_BACKREFS = {
    "0": {"entity_ids": ["e1"], "relation_ids": [], "claim_ids": []},
    "1": {"entity_ids": ["e2"], "relation_ids": ["r1"], "claim_ids": []},
}


@pytest.mark.asyncio
async def test_total_backend_outage_raises_not_silent_success():
    """When EVERY back-ref update fails (a Vespa outage during the back-ref
    phase), the writer must raise — otherwise the KG nodes/edges persist while
    no content doc receives its entity/relation/claim ids and the ingest is
    recorded successful, indistinguishable from a clean run."""
    backend = MagicMock()
    backend.get_document_fields.side_effect = lambda doc_id, **k: {}  # target exists
    backend.update_document_fields.side_effect = ConnectionError("vespa down")

    with pytest.raises(RuntimeError, match="all 2 content back-ref updates failed"):
        await _write_backrefs_to_content(
            backrefs_by_segment=_BACKREFS,
            processing_results=_chunk_results(2),
            source_doc_id="vid",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={},
        )


@pytest.mark.asyncio
async def test_partial_backend_failure_is_tolerated():
    """One doc's failure must not abort the rest — a partial outage still
    persists the back-refs it can and does NOT raise."""
    backend = MagicMock()
    backend.get_document_fields.side_effect = lambda doc_id, **k: {}

    def _update(doc_id, *a, **k):
        if doc_id.endswith("seg_1"):
            raise ConnectionError("one target down")
        return None

    backend.update_document_fields.side_effect = _update

    # Must NOT raise (only one of two failed).
    await _write_backrefs_to_content(
        backrefs_by_segment=_BACKREFS,
        processing_results=_chunk_results(2),
        source_doc_id="vid",
        tenant_id="acme:acme",
        config_manager=_config_manager(),
        backend_resolver=lambda: backend,
        evidence_spans={},
    )
    updated = [c.args[0] for c in backend.update_document_fields.call_args_list]
    assert "vid_seg_0" in updated, "the healthy doc must still get its back-refs"


@pytest.mark.asyncio
async def test_segments_no_content_document_holds_are_named_not_dropped(caplog):
    """Ids of a graph segment no content document holds cannot be written
    back; the writer names those segments instead of returning in silence,
    and still writes the chunk it can place."""
    backend = MagicMock()
    backend.get_document_fields.return_value = {}
    processing_results = {
        "__schema_name__": "video_embeddinggemma2_sv_chunk_30s_acme_acme",
        "video_id": "vid",
        "single_vector_processing": {
            "segments": [{"segment_id": 0, "start_time": 0.0, "end_time": 30.0}]
        },
    }
    backrefs = {
        "0": {"entity_ids": ["e1"], "relation_ids": [], "claim_ids": []},
        "file_0": {"entity_ids": ["e2"], "relation_ids": [], "claim_ids": []},
        "seg_4": {"entity_ids": ["e3"], "relation_ids": [], "claim_ids": []},
    }

    with caplog.at_level(logging.WARNING):
        await _write_backrefs_to_content(
            backrefs_by_segment=backrefs,
            processing_results=processing_results,
            source_doc_id="vid",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={},
        )

    assert [
        (c.args[0], c.args[1]) for c in backend.update_document_fields.call_args_list
    ] == [("vid_seg_0", {"entity_ids": ["e1"], "relation_ids": [], "claim_ids": []})]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "No content document holds graph segments ['file_0', 'seg_4'] of vid: "
        "their entity/relation/claim ids are not written back"
    ]


@pytest.mark.asyncio
async def test_a_document_piece_gets_the_ids_its_own_text_holds(caplog):
    """An entity lands on each piece whose text names it, in any case or
    accent; a relation on each piece its evidence overlaps; an id the text
    nowhere holds is named, not dropped in silence."""
    text = "Marie Curie left Warsaw. In Zürich she met Pierre Curie of ZURICH."
    backend = MagicMock()
    backend.get_document_fields.return_value = {}
    processing_results = {
        "__schema_name__": "document_text_embeddinggemma2_sv_acme_acme",
        "video_id": "notes",
        "document_files": [{"document_id": "notes", "extracted_text": text}],
        "embeddings": {
            "metadata": {
                "window_unit": WINDOW_CHARACTERS,
                "windows": [
                    fed_window("notes_notes_w0000", "notes", 0, 25),
                    fed_window("notes_notes_w0001", "notes", 25, len(text)),
                ],
            }
        },
    }
    ids = ["marie_curie", "warsaw", "zurich", "pierre_curie", "radium"]
    backrefs = {
        "file_0": {
            "entity_ids": ids,
            "relation_ids": ["e1", "e2"],
            "claim_ids": ["e1", "e2"],
        }
    }

    with caplog.at_level(logging.WARNING):
        await _write_backrefs_to_content(
            backrefs_by_segment=backrefs,
            processing_results=processing_results,
            source_doc_id="notes",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={
                "e1": "Warsaw.  In Zürich",
                "e2": "Marie Curie found radium.",
            },
        )

    assert [
        (c.args[0], c.args[1]) for c in backend.update_document_fields.call_args_list
    ] == [
        (
            "notes_notes_w0000",
            {
                "entity_ids": ["marie_curie", "warsaw"],
                "relation_ids": ["e1"],
                "claim_ids": ["e1"],
            },
        ),
        (
            "notes_notes_w0001",
            {
                "entity_ids": ["zurich", "pierre_curie"],
                "relation_ids": ["e1"],
                "claim_ids": ["e1"],
            },
        ),
    ]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "No content document's text of notes holds graph ids ['radium', 'e2'] "
        "of segment file_0: they are not written back"
    ]


@pytest.mark.asyncio
async def test_a_recording_window_gets_the_ids_of_the_speech_it_overlaps(caplog):
    """A transcript segment's ids land on every recording window its speech
    overlaps; a segment no window holds is named."""
    backend = MagicMock()
    backend.get_document_fields.return_value = {}
    processing_results = {
        "__schema_name__": "audio_embeddinggemma2_acme_acme",
        "video_id": "trail",
        "audio_files": [{"audio_id": "trail"}],
        "transcript": {
            "full_text": "a b c",
            "segments": [
                {"start": 2.0, "end": 4.0, "text": "a"},
                {"start": 9.0, "end": 12.0, "text": "b"},
                {"start": 25.0, "end": 26.0, "text": "c"},
            ],
        },
        "embeddings": {
            "metadata": {
                "window_unit": WINDOW_SECONDS,
                "windows": [
                    fed_window("trail_trail_w0000", "trail", 0.0, 10.0),
                    fed_window("trail_trail_w0001", "trail", 10.0, 18.0),
                ],
            }
        },
    }
    backrefs = {
        f"seg_{i}": {"entity_ids": [name], "relation_ids": [], "claim_ids": []}
        for i, name in enumerate(["a", "b", "c"])
    }

    with caplog.at_level(logging.WARNING):
        await _write_backrefs_to_content(
            backrefs_by_segment=backrefs,
            processing_results=processing_results,
            source_doc_id="trail",
            tenant_id="acme:acme",
            config_manager=_config_manager(),
            backend_resolver=lambda: backend,
            evidence_spans={},
        )

    assert [
        (c.args[0], c.args[1]["entity_ids"])
        for c in backend.update_document_fields.call_args_list
    ] == [("trail_trail_w0000", ["a", "b"]), ("trail_trail_w0001", ["b"])]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "No content document holds graph segments ['seg_2'] of trail: their "
        "entity/relation/claim ids are not written back"
    ]
