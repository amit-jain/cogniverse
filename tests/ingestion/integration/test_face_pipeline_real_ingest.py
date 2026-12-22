"""A real video's faces reach the knowledge graph through the production
ingestion path.

``worker._default_processor`` localises the clip, runs the real
``VideoIngestionPipeline`` (keyframes, and the cluster's Whisper for the
transcript, or the transcript a test seeds in its own pipeline cache), then
the per-segment KG stage: GLiNER and the chat LLM (Modal)
extract the transcript's entities and claims, and the face pipeline sends the
keyframes ``KeyframeProcessor`` wrote to the cluster's face-embed service. The
graph lands in a local Vespa. The keyframes carry only ``frame_number``,
``timestamp``, ``filename`` and ``path``, the shape real ingests produce.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
import requests

from tests.ingestion.integration.conftest import kg_documents, worker_environment

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.requires_inference("vllm_asr"),
    pytest.mark.requires_inference("gliner"),
    pytest.mark.requires_inference("vllm_omni_embed"),
    pytest.mark.requires_inference("face_embed"),
]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO_ROOT / "configs" / "schemas"
VIDEOS = REPO_ROOT / "tests/system/resources/videos"
BASE_PROFILE = "video_embeddinggemma2_sv_chunk_30s"
PROFILE = f"{BASE_PROFILE}_faces"


CROWD_TRANSCRIPT = {
    "video_id": "v_-6dz6tBH77I",
    "full_text": "Come on, Serena Williams!",
    "language": "en",
    "duration": 8.0563125,
    "segments": [{"start": 0.0, "end": 7.84, "text": "Come on, Serena Williams!"}],
    "dropped_chunks": [],
}


@pytest.fixture
def worker_env(shared_vespa, inference_endpoints, monkeypatch, tmp_path, request):
    """The worker's environment with the shipped video profile cut into
    keyframes at 0.5 fps instead of chunks: faces are read off keyframes, and
    nothing here is described or embedded."""
    shipped = json.loads((REPO_ROOT / "configs/config.json").read_text())
    profile = shipped["backend"]["profiles"][BASE_PROFILE]
    profile["process_type"] = "frame_based"
    profile["embedding_type"] = "multi_vector"
    profile["pipeline_config"].update(
        extract_keyframes=True,
        keyframe_strategy="fps",
        keyframe_fps=0.5,
        generate_descriptions=False,
        generate_embeddings=False,
    )
    profile["inference_services"].pop("embedding")
    profile["inference_services"].pop("description")
    profile["strategies"]["segmentation"] = {
        "class": "FrameSegmentationStrategy",
        "params": {"fps": 0.5, "threshold": 0.999, "max_frames": 3000},
    }
    profile["strategies"].pop("embedding")
    profile["strategies"].pop("description")
    yield from worker_environment(
        shared_vespa,
        inference_endpoints,
        monkeypatch,
        tmp_path,
        tenant_id=request.param,
        profile_name=PROFILE,
        profile=profile,
    )


async def _seed_transcript(worker_env, clip: str, transcript: dict) -> None:
    """Store ``transcript`` as the clip's cached transcript, through the
    pipeline the worker builds for this tenant and profile."""
    from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
    from cogniverse_runtime.ingestion_worker import worker

    config_manager, schema_loader = worker._prepare_job_context(
        worker_env["service_urls"], schemas_dir=SCHEMAS_DIR
    )
    pipeline = VideoIngestionPipeline(
        tenant_id=worker_env["tenant_id"],
        config_manager=config_manager,
        schema_loader=schema_loader,
        schema_name=PROFILE,
    )
    video_path = VIDEOS / clip
    audio = pipeline.processor_manager.get_processor("audio")
    seeded = {
        **transcript,
        "voice_rule": await asyncio.to_thread(audio.voice_rule, video_path),
    }
    await pipeline.set_cached_transcript(video_path, seeded)
    assert await pipeline.get_cached_transcript(video_path) == seeded


async def _ingest(worker_env, clip: str, caplog) -> tuple[dict, list[str], list[dict]]:
    from cogniverse_runtime.ingestion_worker import queue, worker

    tenant_id = worker_env["tenant_id"]
    job = queue.IngestJob(
        message_id=f"0-{clip}",
        ingest_id=f"ing-{clip}",
        source_url=(VIDEOS / clip).as_uri(),
        profile=PROFILE,
        tenant_id=tenant_id,
        sha=f"sha-{clip}",
    )

    async def mark_graph_pending(pending_job):
        return None

    with caplog.at_level("INFO", logger="cogniverse_runtime.routers.ingestion"):
        result = await worker._default_processor(
            job,
            service_urls=worker_env["service_urls"],
            mark_graph_pending=mark_graph_pending,
            graph_deadline_s=1800,
            schemas_dir=SCHEMAS_DIR,
        )
    face_logs = [
        r.getMessage()
        for r in caplog.records
        if r.name == "cogniverse_runtime.routers.ingestion"
        and r.getMessage().startswith("Face pipeline for source_doc_id=")
    ]
    # The tenant's graph schema was deployed during the run; its search
    # side answers once the new application is activated.
    deadline = time.monotonic() + 60
    while True:
        try:
            documents = kg_documents(worker_env["http_port"], tenant_id)
        except requests.HTTPError:
            if time.monotonic() > deadline:
                raise
            documents = []
        if documents or time.monotonic() > deadline:
            return result, face_logs, documents
        time.sleep(2)


def _face_edges(documents: list[dict]) -> list[tuple]:
    """``(target, segment_id, ts_start, confidence)`` of each face edge.

    The face model's boxes, and so the cluster ids built from them, move by
    a pixel between runs on the cluster; which keyframe and Person an edge
    ties is stable."""
    return sorted(
        (
            d["target_node_id"],
            d["segment_id"],
            round(d["ts_start"], 4),
            d["confidence"],
        )
        for d in documents
        if d.get("doc_type") == "edge"
        and d.get("relation") == "same_as"
        and d.get("provenance") == "face_cluster_temporal"
    )


def _face_nodes(documents: list[dict]) -> list[str]:
    """The keyframe segment of each anonymous face node, from its
    ``face_cluster::<segment>::<x>_<y>`` name."""
    return sorted(
        d["name"].split("::")[1] for d in documents if d.get("kind") == "anonymous_face"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_env", ["faceingest:speaker"], indirect=True)
async def test_a_speakers_faces_are_tied_to_the_person_the_transcript_names(
    worker_env, caplog
):
    # 18 s, one speaker on camera who names himself "Bear Grylls"; the
    # keyframes at 0.5 fps fall every 1.97 s.
    result, face_logs, documents = await _ingest(
        worker_env, "v_-D1gdv_gQyw.mp4", caplog
    )

    assert result["status"] == "completed", result.get("error")
    assert face_logs == [
        "Face pipeline for source_doc_id=v_-D1gdv_gQyw: 4 faces in 10 keyframes, "
        "0 failed keyframes, 3 clusters, 3 same_as edges, 0 anonymous face nodes"
    ]
    assert _face_edges(documents) == [
        ("bear_grylls", "0", 0.0, 1.0),
        ("bear_grylls", "2", 3.9373, 1.0),
        ("bear_grylls", "3", 5.9059, 1.0),
    ]
    assert _face_nodes(documents) == []
    assert "Bear Grylls" in {
        d["name"] for d in documents if d.get("doc_type") == "node"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_env", ["faceingest:crowd"], indirect=True)
async def test_faces_no_transcript_person_covers_become_anonymous_face_nodes(
    worker_env, caplog
):
    # 8 s of a crowd, whose audio Whisper hears as no speech. The test owns
    # the transcript: one segment naming a Person from 0.0 s to 7.84 s
    # covers the first four keyframes, not the fifth at 7.88 s.
    await _seed_transcript(worker_env, "v_-6dz6tBH77I.mp4", CROWD_TRANSCRIPT)
    result, face_logs, documents = await _ingest(
        worker_env, "v_-6dz6tBH77I.mp4", caplog
    )

    assert result["status"] == "completed", result.get("error")
    assert face_logs == [
        "Face pipeline for source_doc_id=v_-6dz6tBH77I: 24 faces in 5 keyframes, "
        "0 failed keyframes, 23 clusters, 19 same_as edges, 4 anonymous face nodes"
    ]
    assert _face_nodes(documents) == ["4", "4", "4", "4"]
    # Which keyframe anchors a cluster that spans two moves between runs, so
    # the edges are pinned by count, Person and the keyframes they cover.
    edges = _face_edges(documents)
    assert len(edges) == 19
    assert {target for target, *_ in edges} == {"serena_williams"}
    assert {segment for _, segment, *_ in edges} == {"0", "1", "2", "3"}
