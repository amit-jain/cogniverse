"""A chunk profile's video carries its knowledge-graph back-references.

``worker._default_processor`` runs the real ``VideoIngestionPipeline`` on the
shipped EmbeddingGemma 2 chunk profile: the cluster's omni-embed service
embeds every chunk and each chunk lands in a local Vespa as the content
document ``<video_id>_seg_<index>``. The test owns the transcript and the chunk
descriptions through the pipeline cache, so the cluster's GLiNER reads fixed
text. The per-segment KG stage then persists the graph and writes, onto each
chunk's content document, the ids of the entities, relations and claims found
in what is said and shown in that chunk.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import requests

from cogniverse_core.common.tenant_utils import canonical_tenant_id
from tests.ingestion.integration.conftest import kg_documents, worker_environment

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO_ROOT / "configs" / "schemas"
CLIP = REPO_ROOT / "tests/system/resources/videos/v_-D1gdv_gQyw.mp4"
VIDEO_ID = "v_-D1gdv_gQyw"
PROFILE = "video_embeddinggemma2_sv_chunk_30s"
TENANT_ID = "chunkkg:backrefs"

# Six-second chunks overlapping by one second cut the 18 s clip into four:
# 0-6, 5-11, 10-16 and 15 s to the end.
SEGMENT_SECONDS = 6.0

TRANSCRIPT = {
    "video_id": VIDEO_ID,
    "full_text": (
        "Marie Curie discovered radium. Bear Grylls walked to Loch Ness. "
        "Ray Mears lit a fire in Glencoe."
    ),
    "language": "en",
    "duration": 17.98,
    "segments": [
        {"start": 1.0, "end": 3.0, "text": "Marie Curie discovered radium."},
        # Spoken across the boundary of the first two chunks.
        {"start": 5.2, "end": 5.8, "text": "Bear Grylls walked to Loch Ness."},
        {"start": 12.0, "end": 14.0, "text": "Ray Mears lit a fire in Glencoe."},
    ],
    "dropped_chunks": [],
}

DESCRIPTIONS = {
    "video_id": VIDEO_ID,
    "descriptions": {
        "0": "A man in a yellow t-shirt stands in a wooded area.",
        "1": "A man kneels on dry grass holding a flint.",
        "2": "Smoke rises from a small campfire.",
        "3": "A man blows on glowing embers beside a river.",
    },
}


@pytest.fixture
def worker_env(shared_vespa, remote_inference, monkeypatch, tmp_path):
    """The worker's environment with the shipped chunk profile cut into
    six-second chunks. The test owns the transcript and the descriptions, so
    transcription and description are never asked: the cluster serves the
    voice detector the transcript is cached under, GLiNER and the embedder."""
    shipped = json.loads((REPO_ROOT / "configs/config.json").read_text())
    profile = shipped["backend"]["profiles"][PROFILE]
    profile["strategies"]["segmentation"]["params"]["segment_duration"] = (
        SEGMENT_SECONDS
    )
    endpoints = {
        service: remote_inference.resolve(service)
        for service in ("clap_embed", "gliner", "vllm_omni_embed")
    }
    yield from worker_environment(
        shared_vespa,
        endpoints,
        monkeypatch,
        tmp_path,
        tenant_id=TENANT_ID,
        profile_name=PROFILE,
        profile=profile,
        refused_services=("vllm_asr", "vllm_llm_pro"),
    )


async def _seed_pipeline_cache(worker_env) -> None:
    """Store the clip's transcript and chunk descriptions in the pipeline cache
    the worker reads, through the pipeline it builds for this tenant."""
    from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
    from cogniverse_runtime.ingestion_worker import worker

    config_manager, schema_loader = worker._prepare_job_context(
        worker_env["service_urls"], schemas_dir=SCHEMAS_DIR
    )
    pipeline = VideoIngestionPipeline(
        tenant_id=TENANT_ID,
        config_manager=config_manager,
        schema_loader=schema_loader,
        schema_name=PROFILE,
    )
    audio = pipeline.processor_manager.get_processor("audio")
    transcript = {
        **TRANSCRIPT,
        "voice_rule": await asyncio.to_thread(audio.voice_rule, CLIP),
    }
    await pipeline.set_cached_transcript(CLIP, transcript)
    await pipeline.set_cached_descriptions(CLIP, DESCRIPTIONS)
    assert await pipeline.get_cached_transcript(CLIP) == transcript
    assert await pipeline.get_cached_descriptions(CLIP) == DESCRIPTIONS


async def _ingest(worker_env) -> dict:
    from cogniverse_runtime.ingestion_worker import queue, worker

    job = queue.IngestJob(
        message_id="0-chunk-kg",
        ingest_id="ing-chunk-kg",
        source_url=CLIP.as_uri(),
        profile=PROFILE,
        tenant_id=TENANT_ID,
        sha="sha-chunk-kg",
    )

    async def mark_graph_pending(pending_job):
        return None

    return await worker._default_processor(
        job,
        service_urls=worker_env["service_urls"],
        mark_graph_pending=mark_graph_pending,
        graph_deadline_s=1800,
        schemas_dir=SCHEMAS_DIR,
    )


def _content_schema() -> str:
    return f"{PROFILE}_{canonical_tenant_id(TENANT_ID).replace(':', '_')}"


def _content_document_ids(http_port: int) -> list[str]:
    response = requests.get(
        f"http://localhost:{http_port}/search/",
        params={
            "yql": (
                f"select documentid from {_content_schema()} "
                f'where video_id contains "{VIDEO_ID}"'
            ),
            "hits": 50,
        },
        timeout=30,
    )
    response.raise_for_status()
    return sorted(
        child["id"].split("::", 1)[1]
        for child in response.json()["root"].get("children", [])
    )


def _content_fields(http_port: int, doc_id: str) -> dict:
    response = requests.get(
        f"http://localhost:{http_port}/document/v1/content/"
        f"{_content_schema()}/docid/{doc_id}",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["fields"]


def _edge_id(edge: dict) -> str:
    return edge["doc_id"].removeprefix(f"kg_edge_{_tenant_suffix()}_")


def _node_id(node: dict) -> str:
    return node["doc_id"].removeprefix(f"kg_node_{_tenant_suffix()}_")


def _tenant_suffix() -> str:
    return canonical_tenant_id(TENANT_ID).replace(":", "_")


@pytest.mark.asyncio
async def test_each_chunk_carries_the_graph_ids_of_what_is_said_and_shown_in_it(
    worker_env,
):
    await _seed_pipeline_cache(worker_env)
    result = await _ingest(worker_env)
    assert result["status"] == "completed", result.get("error")

    http_port = worker_env["http_port"]
    doc_ids = [f"{VIDEO_ID}_seg_{index}" for index in range(4)]
    assert _content_document_ids(http_port) == doc_ids
    chunks = [_content_fields(http_port, doc_id) for doc_id in doc_ids]
    graph = kg_documents(http_port, TENANT_ID)
    nodes = {_node_id(d): d for d in graph if d["doc_type"] == "node"}
    edges = [d for d in graph if d["doc_type"] == "edge"]

    assert [
        (fields["segment_id"], fields["start_time"], fields["end_time"])
        for fields in chunks
    ] == [(0, 0.0, 6.0), (1, 5.0, 11.0), (2, 10.0, 16.0), (3, 15.0, 17.984632)]

    # What GLiNER finds in the Whisper text spoken in a chunk, then in the
    # chunk's description. The sentence spoken at 5.2-5.8 s lies in the
    # overlap of the first two chunks, so both carry its names.
    assert [fields.get("entity_ids") for fields in chunks] == [
        [
            "marie_curie",
            "radium",
            "bear_grylls",
            "loch_ness",
            "a_man",
            "yellow_t_shirt",
            "wooded_area",
        ],
        ["bear_grylls", "walked", "loch_ness", "a_man", "kneels", "dry_grass", "flint"],
        ["ray_mears", "lit_a_fire", "glencoe", "smoke", "a_small_campfire"],
        ["a_man", "blows", "glowing_embers", "river"],
    ]
    referenced = {e for fields in chunks for e in fields["entity_ids"]}
    assert referenced - set(nodes) == set()

    # The graph anchors each name at the chunk it lies in and that chunk's
    # time range, or the Whisper span spoken in it.
    def anchors(node_id: str) -> list[tuple]:
        return [
            (
                m["segment_id"],
                round(m["ts_start"], 4),
                round(m["ts_end"], 4),
                m["modality"],
            )
            for m in json.loads(nodes[node_id]["mentions"])
        ]

    assert anchors("bear_grylls") == [
        ("0", 1.0, 5.8, "transcript"),
        ("1", 5.2, 5.8, "transcript"),
    ]
    assert anchors("smoke") == [("2", 10.0, 16.0, "vlm")]
    assert anchors("glowing_embers") == [("3", 15.0, 17.9846, "vlm")]

    # Every relation is a claim, and each chunk carries exactly the edges the
    # graph anchors at it.
    assert ("marie_curie", "radium", "0") in {
        (e["source_node_id"], e["target_node_id"], e["segment_id"]) for e in edges
    }
    for index, fields in enumerate(chunks):
        anchored = sorted(_edge_id(e) for e in edges if e["segment_id"] == str(index))
        assert sorted(fields.get("relation_ids") or []) == anchored, index
        assert fields.get("claim_ids") == fields.get("relation_ids"), index
    assert {e["segment_id"] for e in edges} <= {"0", "1", "2", "3"}
