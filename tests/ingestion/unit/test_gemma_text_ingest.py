"""Document text, audio transcripts and code on EmbeddingGemma 2: what each
window is embedded behind and what is fed, through the real generator and
clients against a recording server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "config.json"


class _Backend:
    def __init__(self):
        self.fed = []

    def ingest_documents(self, documents, schema_name=None):
        self.fed.extend(documents)
        return {
            "success_count": len(documents),
            "failed_count": 0,
            "failed_documents": [],
        }


@pytest.fixture
def omni():
    """An embedder whose vector for a text points along the dimension of its
    request order, and a CLAP service that hears every clip as 0.25."""
    texts: list[str] = []
    refuse: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/embed/audio":
                self._answer(200, {"vec": [0.25] * 512})
                return
            body = json.loads(raw)
            refused = any(word in text for word in refuse for text in body["input"])
            rows = []
            for index, text in enumerate(body["input"]):
                vector = [0.0] * 768
                vector[len(texts)] = 2.0
                texts.append(text)
                rows.append({"index": index, "embedding": vector})
            if refused:
                self._answer(400, {"error": "too long"})
            else:
                self._answer(200, {"data": rows})

        def _answer(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", texts, refuse
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _generator(
    url: str, profile_name: str = "document_text_embeddinggemma2_sv", **overrides
) -> tuple[EmbeddingGeneratorImpl, _Backend]:
    profile = json.loads(CONFIG.read_text())["backend"]["profiles"][profile_name]
    backend = _Backend()
    return (
        EmbeddingGeneratorImpl(
            {**profile, "remote_inference_url": url, **overrides},
            backend_client=backend,
        ),
        backend,
    )


def _document(text: str, **extra) -> dict:
    return {
        "document_id": "report",
        "filename": "report.md",
        "path": "/tmp/report.md",
        "document_type": "md",
        "extracted_text": text,
        **extra,
    }


def test_each_window_is_embedded_behind_its_title_and_headings(omni, tmp_path):
    url, texts, _ = omni
    generator, backend = _generator(url)
    intro = "Snow plan. " * 100
    body = "The wall clip was chosen. " * 60
    text = intro + body

    result = generator.generate_embeddings(
        {
            "video_id": "report",
            "source_url": "s3://bucket/report.md",
            "document_files": [
                _document(
                    text, sections=[{"start": len(intro), "headings": ["Decision"]}]
                )
            ],
        },
        tmp_path,
    )

    assert (result.documents_processed, result.documents_fed, result.errors) == (
        len(backend.fed),
        len(backend.fed),
        [],
    )
    stored = [
        (
            doc.id,
            doc.metadata["chunk_index"],
            doc.metadata["chunk_start"],
            doc.metadata["chunk_end"],
            doc.metadata["section_headings"],
        )
        for doc in backend.fed
    ]
    assert stored == [
        ("report_report_w0000", 0, 0, 1286, ""),
        ("report_report_w0001", 1, 1286, 2565, "Decision"),
        ("report_report_w0002", 2, 2565, 2660, "Decision"),
    ]
    assert texts == [
        f"title: {title} | text: {text[start:end]}"
        for title, (_, _, start, end, _) in zip(
            ["report.md", "report.md > Decision", "report.md > Decision"], stored
        )
    ]
    for index, doc in enumerate(backend.fed):
        vector = doc.embeddings["embedding"]["data"]
        assert (vector.shape, vector.dtype) == ((768,), np.float32)
        assert np.flatnonzero(vector).tolist() == [index]
        assert float(vector[index]) == 1.0


def test_a_refused_document_is_an_error_and_feeds_nothing(omni, tmp_path):
    url, _, refuse = omni
    refuse.add("snow")
    generator, backend = _generator(url)

    result = generator.generate_embeddings(
        {
            "video_id": "report",
            "document_files": [_document("a snow plan")],
        },
        tmp_path,
    )

    assert backend.fed == []
    assert result.documents_processed == 0
    [error] = result.errors
    assert "vllm_omni_embed" in str(error) and "rejected the request (400)" in str(
        error
    )


def _clip(path: Path, name: str) -> dict:
    path.write_bytes(b"RIFF")
    return {"audio_id": name, "path": str(path), "filename": f"{name}.wav"}


def _audio_data(clip: dict, transcript: str) -> dict:
    return {
        "video_id": "lecture",
        "source_url": "s3://bucket/lecture.wav",
        "original_filename": "Lecture 4.wav",
        "transcript": {"full_text": transcript, "segments": []},
        "audio_files": [clip],
    }


def test_each_transcript_window_is_embedded_behind_the_clips_name(omni, tmp_path):
    url, texts, _ = omni
    generator, backend = _generator(
        url, "audio_clap_embeddinggemma2", acoustic_endpoint_url=url
    )
    transcript = "She found radium. " * 100

    result = generator.generate_embeddings(
        _audio_data(_clip(tmp_path / "lecture.wav", "lecture"), transcript), tmp_path
    )

    assert (result.documents_fed, result.errors) == (2, [])
    assert [
        (doc.metadata["chunk_start"], doc.metadata["chunk_end"]) for doc in backend.fed
    ] == [(0, 1300), (1300, 1800)]
    assert texts == [
        f"title: Lecture 4.wav | text: {doc.metadata['audio_transcript']}"
        for doc in backend.fed
    ]
    for index, doc in enumerate(backend.fed):
        assert doc.embeddings == {}
        assert doc.metadata["audio_title"] == "Lecture 4.wav"
        assert doc.metadata["acoustic_embedding"] == [0.25] * 512
        vector = doc.metadata["semantic_embedding"]
        assert len(vector) == 768
        assert np.flatnonzero(vector).tolist() == [index]
        assert vector[index] == 1.0


def test_a_silent_clip_is_indexed_by_its_sound_alone(omni, tmp_path):
    url, texts, _ = omni
    generator, backend = _generator(
        url, "audio_clap_embeddinggemma2", acoustic_endpoint_url=url
    )

    result = generator.generate_embeddings(
        _audio_data(_clip(tmp_path / "wind.wav", "wind"), "  "), tmp_path
    )

    assert (result.documents_fed, result.errors) == (1, [])
    [doc] = backend.fed
    assert doc.metadata["acoustic_embedding"] == [0.25] * 512
    assert "semantic_embedding" not in doc.metadata
    assert texts == []


def _chunk(name: str, source: str) -> dict:
    return {
        "document_id": f"store.py:{name}",
        "path": "/src/store.py",
        "extracted_text": source,
        "chunk_name": name,
        "chunk_type": "function",
        "language": "python",
        "signature": f"def {name}():",
        "line_start": 3,
        "line_end": 9,
    }


def test_each_code_chunk_is_embedded_behind_its_file_and_name(omni, tmp_path):
    url, texts, _ = omni
    generator, backend = _generator(url, "code_embeddinggemma2_sv")
    short = "def save():\n    return 1\n"
    long = "def load():\n" + "    total += 1\n" * 450

    result = generator.generate_embeddings(
        {
            "video_id": "store",
            "code_files": [_chunk("save", short), _chunk("load", long)],
        },
        tmp_path,
    )

    assert (result.documents_fed, result.errors) == (3, [])
    assert [
        (
            doc.id,
            doc.metadata["chunk_name"],
            doc.metadata["chunk_index"],
            doc.metadata["chunk_count"],
            len(doc.metadata["source_code"]),
        )
        for doc in backend.fed
    ] == [
        ("store_store.py:save_w0000", "save", 0, 1, len(short)),
        ("store_store.py:load_w0000", "load", 0, 2, 6000),
        ("store_store.py:load_w0001", "load", 1, 2, 762),
    ]
    assert texts == [
        f"title: store.py {doc.metadata['chunk_name']} | text: "
        f"{doc.metadata['source_code']}"
        for doc in backend.fed
    ]
    for index, doc in enumerate(backend.fed):
        vector = doc.embeddings["embedding"]["data"]
        assert (vector.shape, np.flatnonzero(vector).tolist()) == ((768,), [index])


CACHED_COPY = (
    "/tmp/cogniverse-media-cache/acme/prod/media/ae/"
    + "ae" * 32
    + "/"
    + "a7" * 32
    + ".py"
)


@pytest.mark.parametrize(
    "uploaded, read_from, filed_under",
    [
        ({"original_filename": "store.py"}, CACHED_COPY, "store.py"),
        ({"original_filename": "pkg/io/store.py"}, CACHED_COPY, "store.py"),
        ({}, "/src/store.py", "/src/store.py"),
        ({"original_filename": "  "}, "/src/store.py", "/src/store.py"),
    ],
    ids=["uploaded", "uploaded with folders", "read in place", "blank upload name"],
)
def test_a_code_chunk_is_filed_under_the_name_its_file_was_uploaded_as(
    omni, tmp_path, uploaded, read_from, filed_under
):
    """The cache copy an upload is read from is named by its hash; what a
    search hit shows is the uploaded name."""
    url, _, _ = omni
    generator, backend = _generator(url, "code_embeddinggemma2_sv")

    result = generator.generate_embeddings(
        {
            "video_id": "store",
            **uploaded,
            "code_files": [
                {**_chunk("save", "def save():\n    return 1\n"), "path": read_from}
            ],
        },
        tmp_path,
    )

    assert (result.documents_fed, result.errors) == (1, [])
    [doc] = backend.fed
    assert (doc.metadata["file_path"], doc.metadata["chunk_name"]) == (
        filed_under,
        "save",
    )


def test_two_uploads_of_one_file_name_stay_two_items(omni, tmp_path):
    """An item is told apart by its content id, never by its file's name."""
    url, _, _ = omni
    generator, backend = _generator(url, "code_embeddinggemma2_sv")

    for content_id, source in (("a1", "return 1"), ("b2", "return 2")):
        chunk = _chunk("save", f"def save():\n    {source}\n")
        result = generator.generate_embeddings(
            {
                "video_id": content_id,
                "original_filename": "store.py",
                "code_files": [
                    {
                        **chunk,
                        "document_id": f"{content_id}_save_3",
                        "path": CACHED_COPY,
                    }
                ],
            },
            tmp_path,
        )
        assert (result.documents_fed, result.errors) == (1, [])

    assert [
        (doc.id, doc.content_id, doc.metadata["code_id"], doc.metadata["file_path"])
        for doc in backend.fed
    ] == [
        ("a1_a1_save_3_w0000", "a1", "a1_save_3", "store.py"),
        ("b2_b2_save_3_w0000", "b2", "b2_save_3", "store.py"),
    ]


def test_a_refused_code_chunk_fails_alone(omni, tmp_path):
    url, _, refuse = omni
    refuse.add("poison")
    generator, backend = _generator(url, "code_embeddinggemma2_sv")

    result = generator.generate_embeddings(
        {
            "video_id": "store",
            "code_files": [
                _chunk("poison", "def poison(): ..."),
                _chunk("save", "def save(): ..."),
            ],
        },
        tmp_path,
    )

    assert [doc.metadata["chunk_name"] for doc in backend.fed] == ["save"]
    [error] = result.errors
    assert "store_store.py:poison" in str(error)
    assert "rejected the request (400)" in str(error)


def test_concurrent_ingests_keep_their_own_vectors(omni, tmp_path):
    """One generator, two documents at once: each stored vector is the one
    returned for that document's own text."""
    url, texts, _ = omni
    generator, backend = _generator(url)
    generator._load_model()
    barrier = threading.Barrier(2)

    def ingest(name: str) -> None:
        barrier.wait(timeout=5)
        generator.generate_embeddings(
            {"video_id": name, "document_files": [_document(f"about {name}")]},
            tmp_path,
        )

    workers = [threading.Thread(target=ingest, args=(n,)) for n in ("snow", "rain")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert sorted(texts) == [
        "title: report.md | text: about rain",
        "title: report.md | text: about snow",
    ]
    assert {
        doc.content_id: int(np.flatnonzero(doc.embeddings["embedding"]["data"])[0])
        for doc in backend.fed
    } == {
        name: texts.index(f"title: report.md | text: about {name}")
        for name in ("snow", "rain")
    }
