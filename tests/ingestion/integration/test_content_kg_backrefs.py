"""Every content document an ingest feeds carries the knowledge-graph ids of
what its own text says.

``worker._default_processor`` runs the real ``VideoIngestionPipeline`` on a
shipped profile: the cluster's omni-embed service embeds the content and each
piece lands in a local Vespa as a content document. The per-segment KG stage
then persists the graph (the cluster's GLiNER and chat model) and writes onto
each content document the ids of the entities, relations and claims found in
that document's text: a video chunk's speech and description, a text
document's piece, an audio file's transcript window. A test owns any
transcript and description through the pipeline cache, so GLiNER reads fixed
text.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path

import pytest
import requests

from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    WINDOW_CHARACTERS,
    WINDOW_SECONDS,
    fed_window,
)
from tests.ingestion.integration.conftest import kg_documents, worker_environment

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO_ROOT / "configs" / "schemas"
CLIP = REPO_ROOT / "tests/system/resources/videos/v_-D1gdv_gQyw.mp4"
VIDEO_ID = "v_-D1gdv_gQyw"
PROFILE = "video_embeddinggemma2_sv_chunk_30s"
TENANT_ID = "chunkkg:backrefs"
DOCUMENT_PROFILE = "document_text_embeddinggemma2_sv"
DOCUMENT_TENANT_ID = "dockg:backrefs"
AUDIO_PROFILE = "audio_clap_embeddinggemma2"
AUDIO_TENANT_ID = "audiokg:backrefs"
HEARD_AUDIO_PROFILE = "audio_embeddinggemma2"
HEARD_AUDIO_TENANT_ID = "heardkg:backrefs"
AUDIO_CLIP = (
    REPO_ROOT
    / "tests/fixtures/model_references/voice_detection/v_-D1gdv_gQyw_first_6s.flac"
)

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

# Three paragraphs about as long as EmbeddingGemma 2's 1,300-character text
# window: the document is indexed as three pieces, and the names of a paragraph
# sit inside the one piece that holds the middle of it.
DOCUMENT_TEXT = "\n\n".join(
    [
        "The story begins in a cold apartment, where the family kept to a "
        "strict routine of lessons, chores and reading aloud after supper. "
        "The children learned to work quietly and to finish what they began. "
        "Marie Curie was born in Warsaw in 1867, the youngest of five "
        "children of two teachers. Money was always short, and the household "
        "measured every expense against the cost of books and lessons. Her "
        "mother fell ill when she was still young, and the house grew quiet. "
        "She studied in secret classes that moved from one flat to another, "
        "because the authorities of the day forbade such teaching. The "
        "lessons were held late in the evening, and the pupils carried their "
        "notes hidden among sewing and shopping. She worked for years as a "
        "governess to save money for her sister, who had promised to help "
        "her in turn. The two sisters kept that promise to each other, and "
        "letters went back and forth between them through every season of "
        "those long years of waiting. On winter evenings the room was lit by "
        "a single lamp, and the children took turns reading from whatever "
        "book could be borrowed that week. Nothing was wasted: paper was "
        "written on twice, coats were turned and mended, and every coin was "
        "counted before it was spent. Even so, the house was rarely without "
        "visitors, who came to talk late into the night about the future.",
        "At last the moment came to leave home, and she boarded a train with "
        "a folding chair, a trunk of clothes and very little else. The "
        "journey took several days and nights in a crowded carriage. In "
        "Paris she enrolled at the Sorbonne and lived in a small attic room "
        "that was freezing in winter. She often studied in the library until "
        "it closed, then climbed the stairs to her room and worked by "
        "lamplight until long past midnight. There she met Pierre Curie, a "
        "physicist who was studying crystals and magnetism, and the two of "
        "them began to work side by side. They married in a simple ceremony "
        "and spent their honeymoon riding bicycles through the countryside. "
        "Their laboratory was a leaking shed with a glass roof, where the "
        "heat in summer was almost unbearable and the cold in winter was "
        "worse. They stirred heavy pots of ore with iron rods for months on "
        "end, and slowly the work began to yield results. Visitors who came "
        "to the shed were often surprised by how small and bare it was, and "
        "by how much had been achieved inside it. The couple kept careful "
        "accounts of every gram they processed, and they rarely took a day "
        "away from the work. At night the vials on the shelves gave off a "
        "faint glow that they would stop to admire on their way home.",
        "Years of patient work followed, with long days spent measuring and "
        "recording small changes that most observers would have missed. The "
        "results were written up carefully and shared with colleagues. "
        "Their daughter Irene Joliot-Curie later won the Nobel Prize in "
        "Chemistry together with her husband for their work on artificial "
        "radioactivity. The family tradition of research continued across "
        "generations, and the laboratory notebooks from those years are "
        "still too radioactive to handle without protection. Visitors who "
        "wish to read them must sign a waiver and wear protective clothing. "
        "The ceremony took place in Stockholm in the winter of 1935, and "
        "the speeches that evening praised the patience and courage of the "
        "whole family. Many of the people who attended remembered the quiet "
        "dignity of the occasion for the rest of their lives, and wrote "
        "about it long afterwards in letters and memoirs. The prize money "
        "was spent on equipment and on the salaries of young assistants, "
        "many of whom went on to run laboratories of their own. The house "
        "where the family had lived became a place that students visited, "
        "and the old shed was kept for many years as a reminder of how the "
        "work had started with almost nothing but patience and persistence.",
    ]
)

# Six Whisper segments of the 6 s clip whose joined text fills three of
# EmbeddingGemma 2's 1,300-character windows: Snowdonia is named in the first,
# Loch Ness and the Great Glen in the second and Glencoe in the third.
AUDIO_SEGMENTS = [
    "Bear Grylls set out at dawn from a small village in Snowdonia, carrying "
    "only a knife, a length of cord and a flint. The morning was grey and "
    "the wind came off the hills in long cold gusts. He followed a stream "
    "uphill for most of the morning, stopping only to drink and to check "
    "the sky. The path was steep and the stones were slick with moss, so "
    "every step had to be placed with care before he trusted his weight to "
    "it. He talked about the importance of telling someone where you are "
    "going before you set out, and of carrying enough layers to stay warm "
    "if you are forced to stop for a long time on an exposed slope.",
    "By midday the cloud had come down over the ridge and the light began "
    "to fade. He found a hollow under an overhanging rock and decided to "
    "wait there until the weather cleared. He gathered dry heather and "
    "small twigs from beneath the bushes, where the rain had not reached. "
    "He laid them in a neat pile and shaped a small shelter from branches "
    "and moss, testing each part of it against the wind before moving on "
    "to the next. While he waited he ate a handful of berries that he had "
    "picked along the way, and explained how to tell the safe ones from "
    "those that would make you ill if you ate them on an empty stomach.",
    "The rain eased in the late afternoon, and he walked on across open "
    "ground covered in tussocks and bog. Every so often he stopped to look "
    "back along the way he had come and to fix the shape of the land in his "
    "memory. Water ran everywhere in thin silver threads, and the ground "
    "gave way under his boots at every other step. He kept a steady pace "
    "and talked quietly to the camera about how easy it is to lose your "
    "bearings when the cloud is low. He pointed out the way the wind had "
    "bent the grass and the side of the rocks where the lichen grew "
    "thickest, and said that both can help you keep a rough direction.",
    "Later in the journey he reached the shore of Loch Ness, where the "
    "water lay flat and dark under the evening sky. Loch Ness is part of "
    "the Great Glen, he said. He filled his bottle "
    "at the edge and dropped in a purifying tablet, then waited for it to "
    "work before drinking. He explained that even clear water can carry "
    "things that will make you ill, and that a day lost to sickness in the "
    "wild can be far more dangerous than a day lost to bad weather. Then "
    "he sat for a while and watched the light change. A heron stood "
    "motionless in the shallows, and somewhere across the water a dog was "
    "barking. He said that moments like this are the reward for a hard "
    "day, and that he never tires of them however many times they come.",
    "As the light faded he built a small fire from the heather he had "
    "carried all day in his pack. He struck the flint again and again "
    "until a spark caught in a nest of dry grass, then blew on it gently "
    "until a flame appeared. He fed the flame with twigs and then with "
    "thicker sticks, sheltering it from the wind with his body. The warmth "
    "spread slowly, and he held his hands to it and talked about how much "
    "a fire lifts the spirits on a cold night. He slept in short spells, "
    "waking every hour or so to add another stick to the embers and to "
    "listen to the sounds of the hillside around him. Before dawn the "
    "temperature dropped sharply and a thin frost formed on his pack.",
    "The next morning he packed up his camp, scattered the ashes and left "
    "no trace of where he had slept. He walked for hours through the "
    "valley as the sun burned off the last of the mist. The clouds broke "
    "apart and the hills stood out sharp and green against a pale sky. He "
    "climbed one last ridge, looked down over the valley floor, and said "
    "that the hardest part of the journey was behind him. He thanked the "
    "people who had helped along the way and checked his kit one more "
    "time before the final descent, which was steep and loose underfoot "
    "and took far longer than it looked. The trail ended at a road below "
    "the cliffs of Glencoe.",
]

# The speech of the 18 s clip's audio as three Whisper segments; the second is
# said across the end of the first 10 s window.
HEARD_TRANSCRIPT = {
    "video_id": "trail",
    "full_text": TRANSCRIPT["full_text"],
    "language": "en",
    "segments": [
        {"start": 0.5, "end": 3.0, "text": "Marie Curie discovered radium."},
        {"start": 9.0, "end": 11.0, "text": "Bear Grylls walked to Loch Ness."},
        {"start": 14.0, "end": 16.0, "text": "Ray Mears lit a fire in Glencoe."},
    ],
    "dropped_chunks": [],
}

AUDIO_TRANSCRIPT = {
    "video_id": "hike",
    "full_text": " ".join(AUDIO_SEGMENTS),
    "language": "en",
    "duration": 6.0,
    "segments": [
        {"start": float(index), "end": float(index + 1), "text": text}
        for index, text in enumerate(AUDIO_SEGMENTS)
    ],
    "dropped_chunks": [],
}


def _environment(
    shared_vespa,
    remote_inference,
    monkeypatch,
    tmp_path,
    *,
    tenant_id: str,
    profile_name: str,
    profile: dict,
    services: tuple[str, ...],
    refused_services: tuple[str, ...] = (),
):
    endpoints = {service: remote_inference.resolve(service) for service in services}
    yield from worker_environment(
        shared_vespa,
        endpoints,
        monkeypatch,
        tmp_path,
        tenant_id=tenant_id,
        profile_name=profile_name,
        profile=profile,
        refused_services=refused_services,
    )


def _shipped_profile(name: str) -> dict:
    shipped = json.loads((REPO_ROOT / "configs/config.json").read_text())
    return shipped["backend"]["profiles"][name]


@pytest.fixture
def video_env(shared_vespa, remote_inference, monkeypatch, tmp_path):
    """The worker's environment with the shipped chunk profile cut into
    six-second chunks. The test owns the transcript and the descriptions, so
    transcription and description are never asked: the cluster serves the
    voice detector the transcript is cached under, GLiNER and the embedder."""
    profile = _shipped_profile(PROFILE)
    profile["strategies"]["segmentation"]["params"]["segment_duration"] = (
        SEGMENT_SECONDS
    )
    yield from _environment(
        shared_vespa,
        remote_inference,
        monkeypatch,
        tmp_path,
        tenant_id=TENANT_ID,
        profile_name=PROFILE,
        profile=profile,
        services=("clap_embed", "gliner", "vllm_omni_embed"),
        refused_services=("vllm_asr", "vllm_llm_student"),
    )


@pytest.fixture
def document_env(shared_vespa, remote_inference, monkeypatch, tmp_path):
    """The worker's environment with the shipped text-document profile."""
    yield from _environment(
        shared_vespa,
        remote_inference,
        monkeypatch,
        tmp_path,
        tenant_id=DOCUMENT_TENANT_ID,
        profile_name=DOCUMENT_PROFILE,
        profile=_shipped_profile(DOCUMENT_PROFILE),
        services=("gliner", "vllm_omni_embed"),
    )


@pytest.fixture
def audio_env(shared_vespa, remote_inference, monkeypatch, tmp_path):
    """The worker's environment with the shipped audio profile, whose text
    model embeds the transcript in windows. The test owns the transcript, so
    transcription is never asked: the cluster serves the voice detector and
    CLAP, GLiNER and the embedder."""
    yield from _environment(
        shared_vespa,
        remote_inference,
        monkeypatch,
        tmp_path,
        tenant_id=AUDIO_TENANT_ID,
        profile_name=AUDIO_PROFILE,
        profile=_shipped_profile(AUDIO_PROFILE),
        services=("clap_embed", "gliner", "vllm_omni_embed"),
        refused_services=("vllm_asr",),
    )


@pytest.fixture
def heard_audio_env(shared_vespa, remote_inference, monkeypatch, tmp_path):
    """The worker's environment with the shipped audio profile whose
    EmbeddingGemma 2 hears the recording in 10 s windows. The test owns the
    transcript, so transcription is never asked."""
    yield from _environment(
        shared_vespa,
        remote_inference,
        monkeypatch,
        tmp_path,
        tenant_id=HEARD_AUDIO_TENANT_ID,
        profile_name=HEARD_AUDIO_PROFILE,
        profile=_shipped_profile(HEARD_AUDIO_PROFILE),
        services=("clap_embed", "gliner", "vllm_omni_embed"),
        refused_services=("vllm_asr",),
    )


async def _seed_pipeline_cache(
    worker_env, path: Path, transcript: dict, descriptions: dict | None = None
) -> None:
    """Store ``path``'s transcript, and its descriptions when given, in the
    pipeline cache the worker reads, through the pipeline it builds for the
    environment's tenant and profile."""
    from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
    from cogniverse_runtime.ingestion_worker import worker

    config_manager, schema_loader = worker._prepare_job_context(
        worker_env["service_urls"], schemas_dir=SCHEMAS_DIR
    )
    pipeline = VideoIngestionPipeline(
        tenant_id=worker_env["tenant_id"],
        config_manager=config_manager,
        schema_loader=schema_loader,
        schema_name=worker_env["profile"],
    )
    audio = pipeline.processor_manager.get_processor("audio")
    seeded = {
        **transcript,
        "voice_rule": await asyncio.to_thread(audio.voice_rule, path),
    }
    await pipeline.set_cached_transcript(path, seeded)
    assert await pipeline.get_cached_transcript(path) == seeded
    if descriptions is not None:
        await pipeline.set_cached_descriptions(path, descriptions)
        assert await pipeline.get_cached_descriptions(path) == descriptions


async def _ingest(worker_env, path: Path) -> dict:
    from cogniverse_runtime.ingestion_worker import queue, worker

    job = queue.IngestJob(
        message_id=f"0-{path.stem}",
        ingest_id=f"ing-{path.stem}",
        source_url=path.as_uri(),
        profile=worker_env["profile"],
        tenant_id=worker_env["tenant_id"],
        sha=f"sha-{path.stem}",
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


def _tenant_suffix(tenant_id: str) -> str:
    return canonical_tenant_id(tenant_id).replace(":", "_")


def _content_schema(worker_env) -> str:
    return f"{worker_env['profile']}_{_tenant_suffix(worker_env['tenant_id'])}"


def _content_document_ids(worker_env, field: str, value: str) -> list[str]:
    response = requests.get(
        f"http://localhost:{worker_env['http_port']}/search/",
        params={
            "yql": (
                f"select documentid from {_content_schema(worker_env)} "
                f'where {field} contains "{value}"'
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


def _content_fields(worker_env, doc_id: str) -> dict:
    response = requests.get(
        f"http://localhost:{worker_env['http_port']}/document/v1/content/"
        f"{_content_schema(worker_env)}/docid/{doc_id}",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["fields"]


def _edge_id(edge: dict, tenant_id: str) -> str:
    return edge["doc_id"].removeprefix(f"kg_edge_{_tenant_suffix(tenant_id)}_")


def _node_id(node: dict, tenant_id: str) -> str:
    return node["doc_id"].removeprefix(f"kg_node_{_tenant_suffix(tenant_id)}_")


def _assert_relations_lie_where_their_evidence_is(
    pieces: list[dict], edges: list[dict], text: str
):
    """Every relation is a claim, and each relation of the source lies on
    exactly the pieces whose span of ``text`` its evidence overlaps."""
    for fields in pieces:
        assert fields.get("claim_ids") == fields.get("relation_ids")
    for edge in edges:
        evidence = edge["evidence_span"]
        starts = [match.start() for match in re.finditer(re.escape(evidence), text)]
        overlapped = [
            fields["chunk_index"]
            for fields in pieces
            if any(
                fields["chunk_start"] < start + len(evidence)
                and fields["chunk_end"] > start
                for start in starts
            )
        ]
        holding = [
            fields["chunk_index"]
            for fields in pieces
            if edge["doc_id"].rsplit("_", 1)[1] in (fields.get("relation_ids") or [])
        ]
        assert starts, f"evidence not in the text: {evidence!r}"
        assert holding == overlapped, evidence


def _assert_pieces_hold_their_names(
    pieces: list[dict],
    found: list[list[str]],
    graph: list[dict],
    tenant_id: str,
    text: str | None = None,
):
    """Each piece holds the names GLiNER ``found`` for it, in order, and every
    entity only a claim names that lies on it: in a windowed ``text`` the
    pieces naming it, else the pieces holding a claim about it. The claim model
    chooses those names, so they are read from the graph."""
    assert text is None or text.isascii()
    nodes = {_node_id(d, tenant_id) for d in graph if d["doc_type"] == "node"}
    edges = [d for d in graph if d["doc_type"] == "edge"]
    listed = {name for names in found for name in names}
    assert listed <= nodes
    claimed = nodes - listed
    ends = {
        _edge_id(e, tenant_id): {e["source_node_id"], e["target_node_id"]}
        for e in edges
    }
    assert claimed <= {end for pair in ends.values() for end in pair}

    def lies_on(fields: dict) -> set[str]:
        if text is None:
            held = [ends[edge_id] for edge_id in fields.get("relation_ids") or []]
            return claimed & set().union(*held)
        return {
            name
            for name in claimed
            for match in re.finditer(
                r"(?<![a-z0-9])"
                + r"[^a-z0-9]+".join(name.split("_"))
                + r"(?![a-z0-9])",
                text.lower(),
            )
            if match.start() < fields["chunk_end"]
            and match.end() > fields["chunk_start"]
        }

    held = [fields.get("entity_ids") or [] for fields in pieces]
    assert [[name for name in ids if name not in claimed] for ids in held] == found
    assert [sorted(name for name in ids if name in claimed) for ids in held] == [
        sorted(lies_on(fields)) for fields in pieces
    ]


@pytest.mark.asyncio
async def test_each_chunk_carries_the_graph_ids_of_what_is_said_and_shown_in_it(
    video_env,
):
    worker_env = video_env
    await _seed_pipeline_cache(worker_env, CLIP, TRANSCRIPT, DESCRIPTIONS)
    result = await _ingest(worker_env, CLIP)
    assert result["status"] == "completed", result.get("error")

    http_port = worker_env["http_port"]
    doc_ids = [f"{VIDEO_ID}_seg_{index}" for index in range(4)]
    assert _content_document_ids(worker_env, "video_id", VIDEO_ID) == doc_ids
    chunks = [_content_fields(worker_env, doc_id) for doc_id in doc_ids]
    graph = kg_documents(http_port, TENANT_ID)
    nodes = {_node_id(d, TENANT_ID): d for d in graph if d["doc_type"] == "node"}
    edges = [d for d in graph if d["doc_type"] == "edge"]

    assert [
        (fields["segment_id"], fields["start_time"], fields["end_time"])
        for fields in chunks
    ] == [(0, 0.0, 6.0), (1, 5.0, 11.0), (2, 10.0, 16.0), (3, 15.0, 17.984632)]

    # What GLiNER finds in the Whisper text spoken in a chunk, then in the
    # chunk's description. The sentence spoken at 5.2-5.8 s lies in the
    # overlap of the first two chunks, so both carry its names.
    found = [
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
    _assert_pieces_hold_their_names(chunks, found, graph, TENANT_ID)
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
        anchored = sorted(
            _edge_id(e, TENANT_ID) for e in edges if e["segment_id"] == str(index)
        )
        assert sorted(fields.get("relation_ids") or []) == anchored, index
        assert fields.get("claim_ids") == fields.get("relation_ids"), index
    assert {e["segment_id"] for e in edges} <= {"0", "1", "2", "3"}


@pytest.mark.asyncio
async def test_each_document_piece_carries_the_graph_ids_of_its_own_text(
    document_env, tmp_path
):
    path = tmp_path / "kg_pieces.txt"
    path.write_text(DOCUMENT_TEXT)
    result = await _ingest(document_env, path)
    assert result["status"] == "completed", result.get("error")

    doc_ids = [f"kg_pieces_kg_pieces_w{index:04d}" for index in range(3)]
    assert _content_document_ids(document_env, "document_id", "kg_pieces") == doc_ids
    pieces = [_content_fields(document_env, doc_id) for doc_id in doc_ids]
    assert [
        (fields["chunk_index"], fields["chunk_start"], fields["chunk_end"])
        for fields in pieces
    ] == [(0, 0, 1284), (1, 1284, 2570), (2, 2570, 3796)]
    assert result["results"]["embeddings"]["metadata"]["windows"] == [
        fed_window(doc_id, "kg_pieces", fields["chunk_start"], fields["chunk_end"])
        for doc_id, fields in zip(doc_ids, pieces, strict=True)
    ]
    assert result["results"]["embeddings"]["metadata"]["window_unit"] == (
        WINDOW_CHARACTERS
    )

    # What GLiNER finds anywhere in the document, on each piece whose text
    # names it: "ceremony" is found in the third paragraph and named in the
    # second too; "house" and "household" are two names.
    found = [
        [
            "marie_curie",
            "warsaw",
            "1867",
            "household",
            "mother",
            "authorities_of_the_day",
            "family",
            "house",
        ],
        [
            "paris",
            "sorbonne",
            "attic_room",
            "library",
            "pierre_curie",
            "crystals",
            "magnetism",
            "simple_ceremony",
            "countryside",
            "laboratory",
            "leaking_shed",
            "ore",
            "ceremony",
        ],
        [
            "laboratory",
            "irene_joliot_curie",
            "nobel_prize",
            "chemistry",
            "artificial_radioactivity",
            "family",
            "ceremony",
            "stockholm",
            "winter_of_1935",
            "patience_and_courage",
            "house",
            "old_shed",
            "patience_and_persistence",
        ],
    ]
    # A name said only in the second paragraph is on the second piece alone.
    assert [
        index
        for index, fields in enumerate(pieces)
        if "sorbonne" in (fields.get("entity_ids") or [])
    ] == [1]
    graph = kg_documents(document_env["http_port"], DOCUMENT_TENANT_ID)
    _assert_pieces_hold_their_names(
        pieces, found, graph, DOCUMENT_TENANT_ID, DOCUMENT_TEXT
    )
    nodes = {_node_id(d, DOCUMENT_TENANT_ID) for d in graph if d["doc_type"] == "node"}
    referenced = {e for fields in pieces for e in fields.get("entity_ids") or []}
    assert referenced - nodes == set()

    edges = [d for d in graph if d["doc_type"] == "edge"]
    assert ("marie_curie", "warsaw") in {
        (e["source_node_id"], e["target_node_id"]) for e in edges
    }
    _assert_relations_lie_where_their_evidence_is(pieces, edges, DOCUMENT_TEXT)


@pytest.mark.asyncio
async def test_each_audio_window_carries_the_graph_ids_of_its_own_transcript(
    audio_env, tmp_path
):
    path = tmp_path / "hike.flac"
    shutil.copyfile(AUDIO_CLIP, path)
    await _seed_pipeline_cache(audio_env, path, AUDIO_TRANSCRIPT)
    result = await _ingest(audio_env, path)
    assert result["status"] == "completed", result.get("error")

    doc_ids = [f"hike_hike_w{index:04d}" for index in range(3)]
    assert _content_document_ids(audio_env, "audio_id", "hike") == doc_ids
    windows = [_content_fields(audio_env, doc_id) for doc_id in doc_ids]
    assert [
        (fields["chunk_index"], fields["chunk_start"], fields["chunk_end"])
        for fields in windows
    ] == [(0, 0, 1295), (1, 1295, 2591), (2, 2591, 3850)]
    assert result["results"]["embeddings"]["metadata"]["windows"] == [
        fed_window(doc_id, "hike", fields["chunk_start"], fields["chunk_end"])
        for doc_id, fields in zip(doc_ids, windows, strict=True)
    ]
    assert result["results"]["embeddings"]["metadata"]["window_unit"] == (
        WINDOW_CHARACTERS
    )

    # "open ground" is said across the end of the first window, so both
    # windows hold it.
    found = [
        [
            "bear_grylls",
            "dawn",
            "small_village",
            "snowdonia",
            "morning",
            "hills",
            "long_cold_gusts",
            "stream",
            "the_morning",
            "moss",
            "by_midday",
            "the_cloud",
            "the_ridge",
            "a_hollow_under_an_overhanging_rock",
            "the_weather_cleared",
            "dry_heather",
            "small_twigs",
            "beneath_the_bushes",
            "berries",
            "the_rain",
            "open_ground",
            "heather",
            "the_hills",
        ],
        [
            "the_cloud",
            "open_ground",
            "tussocks_and_bog",
            "water",
            "thin_silver_threads",
            "the_ground",
            "camera",
            "lichen",
            "loch_ness",
            "great_glen",
            "purifying_tablet",
            "heron",
            "dog",
            "moments_like_this",
            "reward",
            "as_the_light_faded",
        ],
        [
            "dawn",
            "morning",
            "hills",
            "heather",
            "until_a_flame_appeared",
            "spirits",
            "the_hillside",
            "before_dawn",
            "the_temperature_dropped_sharply",
            "the_next_morning",
            "the_valley",
            "mist",
            "clouds",
            "the_hills",
            "the_hardest_part_of_the_journey",
            "the_final_descent",
            "the_trail",
            "road",
            "glencoe",
        ],
    ]
    # A place named only in the middle of the transcript is on the middle
    # window alone.
    assert [
        index
        for index, fields in enumerate(windows)
        if "loch_ness" in (fields.get("entity_ids") or [])
    ] == [1]
    graph = kg_documents(audio_env["http_port"], AUDIO_TENANT_ID)
    _assert_pieces_hold_their_names(
        windows, found, graph, AUDIO_TENANT_ID, AUDIO_TRANSCRIPT["full_text"]
    )
    nodes = {_node_id(d, AUDIO_TENANT_ID) for d in graph if d["doc_type"] == "node"}
    referenced = {e for fields in windows for e in fields.get("entity_ids") or []}
    assert referenced - nodes == set()
    edges = [d for d in graph if d["doc_type"] == "edge"]
    assert ("loch_ness", "great_glen") in {
        (e["source_node_id"], e["target_node_id"]) for e in edges
    }
    _assert_relations_lie_where_their_evidence_is(
        windows, edges, AUDIO_TRANSCRIPT["full_text"]
    )


@pytest.mark.asyncio
async def test_each_heard_audio_window_carries_the_graph_ids_of_its_speech(
    heard_audio_env, tmp_path
):
    from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor

    path = tmp_path / "trail.wav"
    path.write_bytes(AudioProcessor._extract_audio_wav(CLIP))
    await _seed_pipeline_cache(heard_audio_env, path, HEARD_TRANSCRIPT)
    result = await _ingest(heard_audio_env, path)
    assert result["status"] == "completed", result.get("error")

    doc_ids = ["trail_trail_w0000", "trail_trail_w0001"]
    assert _content_document_ids(heard_audio_env, "audio_id", "trail") == doc_ids
    windows = [_content_fields(heard_audio_env, doc_id) for doc_id in doc_ids]
    assert [
        (fields["chunk_index"], fields["chunk_start"], fields["chunk_end"])
        for fields in windows
    ] == [(0, 0.0, 10.0), (1, 10.0, 18.064125)]
    assert result["results"]["embeddings"]["metadata"]["windows"] == [
        fed_window(doc_id, "trail", fields["chunk_start"], fields["chunk_end"])
        for doc_id, fields in zip(doc_ids, windows, strict=True)
    ]
    assert result["results"]["embeddings"]["metadata"]["window_unit"] == (
        WINDOW_SECONDS
    )

    # A window holds the names of every segment its speech overlaps, the rule
    # its audio_transcript is cut by.
    found = [
        ["marie_curie", "radium", "bear_grylls", "walked", "loch_ness"],
        ["bear_grylls", "walked", "loch_ness", "ray_mears", "lit_a_fire", "glencoe"],
    ]
    graph = kg_documents(heard_audio_env["http_port"], HEARD_AUDIO_TENANT_ID)
    _assert_pieces_hold_their_names(windows, found, graph, HEARD_AUDIO_TENANT_ID)
    edges = [d for d in graph if d["doc_type"] == "edge"]
    claimed = {
        (e["source_node_id"], e["target_node_id"], e["segment_id"]): _edge_id(
            e, HEARD_AUDIO_TENANT_ID
        )
        for e in edges
    }
    assert ("marie_curie", "radium", "seg_0") in claimed
    for fields in windows:
        assert fields.get("claim_ids") == fields.get("relation_ids")
    assert [sorted(fields.get("relation_ids") or []) for fields in windows] == [
        sorted(
            edge_id
            for (_, _, segment), edge_id in claimed.items()
            if segment in ("seg_0", "seg_1")
        ),
        sorted(
            edge_id
            for (_, _, segment), edge_id in claimed.items()
            if segment in ("seg_1", "seg_2")
        ),
    ]
