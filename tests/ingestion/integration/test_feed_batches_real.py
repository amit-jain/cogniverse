"""A source that becomes many documents is fed FEED_BATCH_SIZE at a time.

Text documents, code, CLAP audio and EmbeddingGemma 2 audio: each source here
becomes 2 * FEED_BATCH_SIZE + 3 documents, embedded by the served model of
its shipped profile and fed into the tenant's schema on a real Vespa. A feed
the backend refuses names exactly its documents while the other feeds land;
a repeat stores every document once.
"""

from __future__ import annotations

import json
import logging
import wave
from pathlib import Path

import numpy as np
import pytest

from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    FEED_BATCH_SIZE,
    EmbeddingGeneratorImpl,
)
from cogniverse_vespa.ingestion_client import VespaPyClient
from tests.utils.vespa_test_helpers import (
    RecordingFeeds,
    deploy_tenant_schema,
    schema_full_name,
    stored_document_ids,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_docker,
    pytest.mark.requires_models,
    pytest.mark.slow,
]

PROFILES = json.loads(Path("configs/config.json").read_text())["backend"]["profiles"]
SCHEMAS_DIR = Path("configs/schemas")
TENANT = "feed_batches_rt"
COUNT = 2 * FEED_BATCH_SIZE + 3
SOURCE = "batched"


def _client(http_port: int, schema: str, base: str) -> VespaPyClient:
    client = VespaPyClient(
        config={
            "schema_name": schema,
            "base_schema_name": base,
            "url": "http://localhost",
            "port": http_port,
            "schema_loader": FilesystemSchemaLoader(SCHEMAS_DIR),
        }
    )
    client.connect()
    return client


def _colbert(remote_inference, service: str):
    endpoint = remote_inference.resolve(service)
    model, _ = RemoteColBERTLoader(
        endpoint.model_id,
        {"remote_inference_url": endpoint.base_url},
        _resolved_headers=dict(endpoint.headers),
    ).load_model()
    return model


def _wav(path: Path, seconds: float, hz: float) -> Path:
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    samples = (0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return path


def _text_source(_tmp_path):
    files = [
        {
            "document_id": f"d{n:03d}",
            "filename": f"d{n:03d}.txt",
            "path": f"/{SOURCE}/d{n:03d}.txt",
            "document_type": "txt",
            "extracted_text": f"Shipment {n} left the north warehouse on time.",
        }
        for n in range(COUNT)
    ]
    ids = [f"{SOURCE}_d{n:03d}_w0000" for n in range(COUNT)]
    return {"video_id": SOURCE, "document_files": files}, ids


def _code_source(_tmp_path):
    chunks = [
        {
            "document_id": f"c{n:03d}",
            "path": f"src/module_{n:03d}.py",
            "chunk_name": f"total_{n}",
            "chunk_type": "function",
            "language": "python",
            "signature": f"def total_{n}(values)",
            "line_start": 1,
            "line_end": 2,
            "extracted_text": f"def total_{n}(values):\n    return sum(values) + {n}\n",
        }
        for n in range(COUNT)
    ]
    ids = [f"{SOURCE}_c{n:03d}_w0000" for n in range(COUNT)]
    return {"video_id": SOURCE, "code_files": chunks}, ids


def _audio_source(tmp_path):
    clip = _wav(tmp_path / "tone.wav", 2.0, 440.0)
    files = [
        {"audio_id": f"a{n:03d}", "filename": f"a{n:03d}.wav", "path": str(clip)}
        for n in range(COUNT)
    ]
    ids = [f"{SOURCE}_a{n:03d}_w0000" for n in range(COUNT)]
    transcript = {
        "full_text": "the tone rings for two seconds",
        "segments": [],
        "duration": 2.0,
        "language": "en",
    }
    return {"video_id": SOURCE, "audio_files": files, "transcript": transcript}, ids


def _clap_generator(remote_inference, schema, feeds):
    colbert = _colbert(remote_inference, "colbert_pylate")
    config = dict(
        PROFILES["audio_clap_semantic"],
        schema_name=schema,
        remote_inference_url=colbert.endpoint_url,
        acoustic_endpoint_url=remote_inference.resolve("clap_embed").base_url,
    )
    generator = EmbeddingGeneratorImpl(config, logging.getLogger(__name__), feeds)
    generator.colbert_model = colbert
    return generator


def _omni_generator(profile):
    def build(remote_inference, schema, feeds):
        config = dict(
            PROFILES[profile],
            schema_name=schema,
            remote_inference_url=remote_inference.resolve("vllm_omni_embed").base_url,
            acoustic_endpoint_url=remote_inference.resolve("clap_embed").base_url,
        )
        return EmbeddingGeneratorImpl(config, logging.getLogger(__name__), feeds)

    return build


def _colbert_generator(profile, service):
    def build(remote_inference, schema, feeds):
        colbert = _colbert(remote_inference, service)
        config = dict(
            PROFILES[profile],
            schema_name=schema,
            remote_inference_url=colbert.endpoint_url,
        )
        generator = EmbeddingGeneratorImpl(config, logging.getLogger(__name__), feeds)
        generator.colbert_model = colbert
        return generator

    return build


PATHS = {
    "gemma_document_text": (
        "document_text_embeddinggemma2_sv",
        _omni_generator("document_text_embeddinggemma2_sv"),
        _text_source,
    ),
    "gemma_code": (
        "code_embeddinggemma2_sv",
        _omni_generator("code_embeddinggemma2_sv"),
        _code_source,
    ),
    "gemma_clap_audio": (
        "audio_clap_embeddinggemma2",
        _omni_generator("audio_clap_embeddinggemma2"),
        _audio_source,
    ),
    "document_text": (
        "document_text",
        _colbert_generator("document_text_semantic", "colbert_pylate"),
        _text_source,
    ),
    "code": (
        "code_lateon_mv",
        _colbert_generator("code_lateon_mv", "code_colbert_pylate"),
        _code_source,
    ),
    "clap_audio": ("audio_content", _clap_generator, _audio_source),
    "omni_audio": (
        "audio_embeddinggemma2",
        _omni_generator("audio_embeddinggemma2"),
        _audio_source,
    ),
}


# The paths whose text encoder is an opt-in service.
OPT_IN = {
    "document_text": "colbert_pylate",
    "code": "code_colbert_pylate",
    "clap_audio": "colbert_pylate",
}


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(path, marks=pytest.mark.requires_inference(OPT_IN[path]))
        if path in OPT_IN
        else path
        for path in sorted(PATHS)
    ],
)
def test_a_source_of_many_documents_feeds_in_batches_and_names_a_refused_feed(
    path, shared_vespa, remote_inference, tmp_path
):
    base, build, source = PATHS[path]
    tenant = f"{TENANT}_{path}"
    schema = deploy_tenant_schema(shared_vespa, tenant_id=tenant, base_schema_name=base)
    http_port = shared_vespa["http_port"]
    live = _client(http_port, schema, base)
    unknown = _client(http_port, schema_full_name(base, "nosuch_feed_tenant"), base)
    video_data, ids = source(tmp_path)
    second_feed = ids[FEED_BATCH_SIZE : 2 * FEED_BATCH_SIZE]

    refusing = RecordingFeeds(live, unknown, refused=2)
    result = build(remote_inference, schema, refusing).generate_embeddings(
        video_data, output_dir=tmp_path
    )
    assert refusing.batches == [
        ids[:FEED_BATCH_SIZE],
        second_feed,
        ids[2 * FEED_BATCH_SIZE :],
    ]
    assert [(e["segment_id"], e["error_type"]) for e in result.errors] == [
        (doc_id, "FeedRejected") for doc_id in second_feed
    ]
    assert (result.documents_processed, result.documents_fed) == (
        COUNT,
        COUNT - FEED_BATCH_SIZE,
    )
    assert stored_document_ids(http_port, schema) == set(ids) - set(second_feed)

    healthy = RecordingFeeds(live, unknown)
    result = build(remote_inference, schema, healthy).generate_embeddings(
        video_data, output_dir=tmp_path
    )
    assert healthy.batches == [
        ids[:FEED_BATCH_SIZE],
        second_feed,
        ids[2 * FEED_BATCH_SIZE :],
    ]
    assert (result.errors, result.documents_processed, result.documents_fed) == (
        [],
        COUNT,
        COUNT,
    )
    assert stored_document_ids(http_port, schema) == set(ids)
