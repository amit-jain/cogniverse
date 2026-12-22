"""In-process coverage of POST /ingestion/upload's success envelope.

The success branch (the 202-style async envelope, the wait=true synchronous
result, and the force=true idempotency bypass) had assertions only in
docker-backed integration + e2e; a no-Docker ci_fast run never pinned it —
the exact surface where a force/idempotency regression once shipped. These
mount the router with minio_client.upload_bytes + enqueue_ingestion stubbed
and assert the response body plus that wait/force reach enqueue_ingestion.

wait/wait_timeout/force are FastAPI Query params: they MUST be sent in the
query string. Posting them as multipart form fields silently applies the
defaults (the footgun the audit flagged) — the last test pins that contract.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_core import redis_client as redis_client_mod
from cogniverse_runtime.ingestion_worker import minio_client, submit_api
from cogniverse_runtime.ingestion_worker.submit_api import (
    EnqueueResult,
    StatusStreamUnavailable,
)
from cogniverse_runtime.routers import ingestion as ingestion_router

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

_SOURCE_URL = "s3://bucket/acme/v.mp4"
_TENANT_DEFAULT_PROFILE = "tenant_video_chunked"
_REAL_UPLOAD_BYTES = minio_client.upload_bytes
_EXPLICIT_PROFILE = "explicit_video_frames"
_EXPLICIT_DOCUMENT_PROFILE = "explicit_document_pages"
_EXPLICIT_AUDIO_PROFILE = "explicit_audio_segments"
_EXPLICIT_IMAGE_PROFILE = "explicit_image_frames"
_STRATEGYLESS_DOCUMENT_PROFILE = "explicit_document_no_strategies"
_TEXT_DOCUMENT_PROFILE = "document_text_files"
_PDF_DOCUMENT_PROFILE = "document_pdf_pages"
_AUDIO_FILE_PROFILE = "audio_files"
_IMAGE_FILE_PROFILE = "image_files"
_CODE_PROFILE = "python_code"
_UNSEGMENTED_PROFILE = "embedding_only"


def _profile_config(
    profile_type: str = "video",
    segmentation: str = "ChunkSegmentationStrategy",
    params: dict | None = None,
) -> dict:
    return {
        "type": profile_type,
        "strategies": {
            "segmentation": {"class": segmentation, "params": params or {}},
        },
    }


@pytest.fixture
def upload_client(monkeypatch):
    """Router mounted with a configured backend and stubbed minio/redis/queue.

    ``captured`` records the kwargs the route passes to enqueue_ingestion, and
    ``enqueue_result`` is the result the stub returns (a test sets its
    final_event to exercise the wait=true synchronous branch).
    """
    app = FastAPI()
    app.include_router(ingestion_router.router, prefix="/ingestion")

    sys_cfg = SimpleNamespace(
        search_backend="vespa",
        redis_url="redis://stub",
        minio_endpoint="minio://stub",
    )
    cm = MagicMock()
    cm.get_system_config.return_value = sys_cfg
    app.dependency_overrides[ingestion_router.get_config_manager_dependency] = lambda: (
        cm
    )

    async def _tenant_ok(tenant_id: str) -> None:
        return None

    monkeypatch.setattr(ingestion_router, "assert_tenant_exists", _tenant_ok)
    # The process's task event store, which the route hands to the submit.
    task_events = object()
    monkeypatch.setattr(ingestion_router, "_task_event_store", task_events)
    captured: dict = {}
    state = {
        "result": EnqueueResult(
            ingest_id="ing-1",
            sha="sha-abc",
            state="queued",
            existing=False,
            final_event=None,
        ),
        "enqueued": [],
        "profile_barrier": None,
        "profile_threads": [],
        "tenant_defaults": {"acme:acme": _TENANT_DEFAULT_PROFILE},
        "image_default": _IMAGE_FILE_PROFILE,
        "document_default": {"profile": _PDF_DOCUMENT_PROFILE},
        "results": {},
        "enqueue_errors": {},
        "uploads": [],
        "task_events": task_events,
    }

    def _upload(content, **kwargs):
        state["uploads"].append((content, kwargs))
        return _SOURCE_URL

    monkeypatch.setattr(minio_client, "upload_bytes", _upload, raising=True)

    async def _get_redis(url):
        return MagicMock()

    monkeypatch.setattr(redis_client_mod, "get_redis", _get_redis, raising=True)

    class _Config:
        def __init__(self, tenant_id: str):
            self.tenant_id = tenant_id

        def get(self, key, default=None):
            if key == "backend":
                return {
                    "profiles": {
                        _TENANT_DEFAULT_PROFILE: _profile_config(),
                        _EXPLICIT_PROFILE: _profile_config(),
                        _EXPLICIT_DOCUMENT_PROFILE: _profile_config("document"),
                        _EXPLICIT_AUDIO_PROFILE: _profile_config("audio"),
                        _EXPLICIT_IMAGE_PROFILE: _profile_config("image"),
                        _STRATEGYLESS_DOCUMENT_PROFILE: {
                            "type": "document",
                            "strategies": {},
                        },
                        _TEXT_DOCUMENT_PROFILE: _profile_config(
                            "document", "DocumentSegmentationStrategy"
                        ),
                        _PDF_DOCUMENT_PROFILE: _profile_config(
                            "document", "DocumentVisualSegmentationStrategy"
                        ),
                        _AUDIO_FILE_PROFILE: _profile_config(
                            "audio", "AudioFileSegmentationStrategy"
                        ),
                        _IMAGE_FILE_PROFILE: _profile_config(
                            "image", "ImageSegmentationStrategy"
                        ),
                        _CODE_PROFILE: _profile_config(
                            "code",
                            "CodeSegmentationStrategy",
                            {"languages": ["python"]},
                        ),
                        _UNSEGMENTED_PROFILE: {
                            "type": "document",
                            "strategies": {
                                "embedding": {
                                    "class": "DocumentTextEmbeddingStrategy",
                                    "params": {},
                                }
                            },
                        },
                    },
                    "default_profiles": {
                        "video": {
                            "profile": state["tenant_defaults"].get(
                                self.tenant_id, _TENANT_DEFAULT_PROFILE
                            )
                        },
                        "image": {"profile": state["image_default"]},
                        "document": state["document_default"],
                    },
                }
            if key == "active_video_profile":
                return state["tenant_defaults"].get(
                    self.tenant_id, _TENANT_DEFAULT_PROFILE
                )
            return default

    def _get_config(*, tenant_id, config_manager):
        del config_manager
        state["profile_threads"].append(threading.get_ident())
        barrier = state["profile_barrier"]
        if barrier is not None:
            barrier.wait(timeout=5)
        return _Config(tenant_id)

    monkeypatch.setattr(ingestion_router, "get_config", _get_config, raising=False)

    async def _enqueue(redis, **kwargs):
        captured.update(kwargs)
        state["enqueued"].append(dict(kwargs))
        if kwargs["profile"] in state["enqueue_errors"]:
            raise state["enqueue_errors"][kwargs["profile"]]
        return state["results"].get(kwargs["profile"], state["result"])

    monkeypatch.setattr(submit_api, "enqueue_ingestion", _enqueue, raising=True)

    state["application"] = app
    with TestClient(app) as client:
        yield client, captured, state


def _post(client, query="", data=None):
    return client.post(
        f"/ingestion/upload{query}",
        files={"file": ("v.mp4", b"video-bytes", "video/mp4")},
        data={"tenant_id": "acme:acme", **(data or {})},
    )


def test_async_default_returns_queued_envelope(upload_client):
    client, captured, state = upload_client

    resp = _post(client)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ingest_id"] == "ing-1"
    assert body["sha"] == "sha-abc"
    assert body["state"] == "queued"
    assert body["existing"] is False
    assert body["status"] == "queued"
    assert body["wait_timed_out"] is False
    assert body["source_url"] == _SOURCE_URL
    assert body["filename"] == "v.mp4"
    assert captured["filename"] == "v.mp4"
    # Defaults reached the queue: not a synchronous wait, no idempotency bypass.
    assert captured["wait"] is False
    assert captured["force"] is False
    assert captured["wait_timeout"] == 300
    assert captured["profile"] == _TENANT_DEFAULT_PROFILE
    assert captured["task_events"] is state["task_events"]


@pytest.mark.parametrize(
    "profile",
    [
        _EXPLICIT_PROFILE,
        _EXPLICIT_DOCUMENT_PROFILE,
        _EXPLICIT_AUDIO_PROFILE,
        _EXPLICIT_IMAGE_PROFILE,
    ],
)
def test_explicit_valid_profile_overrides_tenant_default(upload_client, profile):
    """An explicitly named profile wins over the tenant default — in any
    modality. The caller picked the profile deliberately, so document, audio
    and image profiles are as valid a choice as video; only the *default*
    branch picks by the file's type. A video-only assertion here is what let
    a cross-modality 422 regression reach the e2e gate."""
    client, captured, _ = upload_client

    resp = _post(client, data={"profile": profile})

    assert resp.status_code == 200, resp.text
    assert captured["profile"] == profile


def test_wait_and_force_query_params_drive_synchronous_success(upload_client):
    client, captured, state = upload_client
    state["result"] = EnqueueResult(
        ingest_id="ing-2",
        sha="sha-xyz",
        state="complete",
        existing=False,
        final_event={
            "result": {
                "video_id": "vid-9",
                "chunks": 3,
                "documents_fed": 5,
                "graph_nodes": 2,
                "graph_edges": 1,
            }
        },
    )

    resp = _post(client, query="?wait=true&force=true")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "success"
    assert body["video_id"] == "vid-9"
    assert body["chunks_created"] == 3
    assert body["documents_fed"] == 5
    assert body["graph_nodes"] == 2
    assert body["graph_edges"] == 1
    assert body == {
        "ingest_id": "ing-2",
        "sha": "sha-xyz",
        "state": "complete",
        "existing": False,
        "filename": "v.mp4",
        "source_url": _SOURCE_URL,
        "profile": _TENANT_DEFAULT_PROFILE,
        "beside": [],
        "video_id": "vid-9",
        "chunks_created": 3,
        "documents_fed": 5,
        "status": "success",
        "wait_timed_out": False,
        "graph_nodes": 2,
        "graph_edges": 1,
        "transcript_dropped_chunks": [],
    }
    # The query params were honored, not the defaults.
    assert captured["wait"] is True
    assert captured["force"] is True


def test_wait_surfaces_the_chunks_dropped_from_the_transcript(upload_client):
    client, _, state = upload_client
    dropped = [
        {
            "chunk_index": 1,
            "start_s": 29.3,
            "end_s": 58.3,
            "heard": "voice",
            "reason": "garbled",
            "compression_ratios": [3.58, 36.47],
        }
    ]
    state["result"] = EnqueueResult(
        ingest_id="ing-4",
        sha="sha-drop",
        state="complete",
        existing=False,
        final_event={
            "result": {
                "video_id": "vid-4",
                "chunks": 2,
                "documents_fed": 2,
                "transcript_dropped_chunks": dropped,
            }
        },
    )

    resp = _post(client, query="?wait=true")

    assert resp.status_code == 200, resp.text
    assert resp.json()["transcript_dropped_chunks"] == dropped
    assert resp.json()["status"] == "success"


def test_wait_surfaces_the_terminal_error_of_a_failed_run(upload_client):
    """A failed terminal event names its cause on the response: the worker's
    ``error`` and ``error_type`` ride along with ``status == "failed"`` so a
    caller never has to reconstruct the reason from pod logs."""
    client, _, state = upload_client
    state["result"] = EnqueueResult(
        ingest_id="ing-3",
        sha="sha-fail",
        state="failed",
        existing=False,
        final_event={
            "state": "failed",
            "ingest_id": "ing-3",
            "error": "graph extraction failed for ingest ing-3",
            "error_type": "GraphStageIncomplete",
        },
    )

    resp = _post(client, query="?wait=true&force=true")

    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "ingest_id": "ing-3",
        "sha": "sha-fail",
        "state": "failed",
        "existing": False,
        "filename": "v.mp4",
        "source_url": _SOURCE_URL,
        "profile": _TENANT_DEFAULT_PROFILE,
        "beside": [],
        "video_id": None,
        "chunks_created": 0,
        "documents_fed": 0,
        "status": "failed",
        "wait_timed_out": False,
        "graph_nodes": 0,
        "graph_edges": 0,
        "transcript_dropped_chunks": [],
        "error": "graph extraction failed for ingest ing-3",
        "error_type": "GraphStageIncomplete",
    }


def test_lapsed_wait_returns_202_with_the_last_observed_state(upload_client):
    """A wait that lapses before a terminal event is not a queued job: the
    envelope carries the state the status stream last showed, says the wait
    lapsed, and surfaces the retrying error so the caller can decide whether
    to keep polling."""
    client, _, state = upload_client
    state["result"] = EnqueueResult(
        ingest_id="ing-4",
        sha="sha-lapsed",
        state="retrying",
        existing=False,
        final_event=None,
        wait_timed_out=True,
        last_event={
            "state": "retrying",
            "ingest_id": "ing-4",
            "error": "graph extraction left 46 failed writes for ingest ing-4",
            "error_type": "GraphStageIncomplete",
        },
    )

    resp = _post(client, query="?wait=true&wait_timeout=60")

    assert resp.status_code == 202, resp.text
    assert resp.json() == {
        "ingest_id": "ing-4",
        "sha": "sha-lapsed",
        "state": "retrying",
        "existing": False,
        "filename": "v.mp4",
        "source_url": _SOURCE_URL,
        "profile": _TENANT_DEFAULT_PROFILE,
        "beside": [],
        "status": "wait_timeout",
        "wait_timed_out": True,
        "error": "graph extraction left 46 failed writes for ingest ing-4",
        "error_type": "GraphStageIncomplete",
    }


def test_a_wait_longer_than_a_proxy_holds_the_connection_is_refused(upload_client):
    """k3d's load balancer closes a connection silent for 600 s, and a waited
    upload is silent until its reply: the longest wait stays a minute under
    it, and a longer one is refused before the file is stored or queued."""
    client, _, state = upload_client

    longest = _post(client, query="?wait=true&wait_timeout=540")
    refused = _post(client, query="?wait=true&wait_timeout=541")

    assert longest.status_code == 200, longest.text
    assert refused.status_code == 422, refused.text
    assert refused.json() == {
        "detail": [
            {
                "type": "less_than_equal",
                "loc": ["query", "wait_timeout"],
                "msg": "Input should be less than or equal to 540",
                "input": "541",
                "ctx": {"le": 540},
            }
        ]
    }
    assert [kwargs["wait_timeout"] for kwargs in state["enqueued"]] == [540]
    assert len(state["uploads"]) == 1


def test_lost_status_stream_during_wait_returns_503(upload_client, monkeypatch):
    client, _, _ = upload_client

    async def _enqueue(redis, **kwargs):
        raise StatusStreamUnavailable(
            "No status events for ingest ing-5 within 60s: the status stream is "
            "missing or expired, so its state cannot be reported"
        )

    monkeypatch.setattr(submit_api, "enqueue_ingestion", _enqueue, raising=True)

    resp = _post(client, query="?wait=true&wait_timeout=60")

    assert resp.status_code == 503, resp.text
    assert resp.json() == {
        "detail": {
            "error": "ingest_status_unknown",
            "message": "The ingest's status stream is gone; its state is unknown.",
            "failure": "StatusStreamUnavailable",
            "tenant_id": "acme:acme",
        }
    }


def test_force_replaces_the_stored_object_and_the_default_does_not(upload_client):
    client, _, state = upload_client

    assert _post(client).status_code == 200
    assert _post(client, query="?force=true").status_code == 200

    assert [kwargs for _, kwargs in state["uploads"]] == [
        {
            "tenant_id": "acme:acme",
            "filename": "v.mp4",
            "content_type": "video/mp4",
            "replace": False,
        },
        {
            "tenant_id": "acme:acme",
            "filename": "v.mp4",
            "content_type": "video/mp4",
            "replace": True,
        },
    ]


def test_wait_and_force_as_form_fields_are_ignored(upload_client):
    """Contract guard: wait/force are Query params. Posting them as form fields
    applies the defaults (the route runs async, force off) — send them in the
    query string or they silently do nothing."""
    client, captured, _ = upload_client

    resp = _post(client, data={"wait": "true", "force": "true"})

    assert resp.status_code == 200, resp.text
    assert captured["wait"] is False
    assert captured["force"] is False


def test_minio_outage_returns_503_not_500(upload_client, monkeypatch):
    """A MinIO/S3 outage mid-transfer (botocore ClientError/connection error)
    is a transient backend fault, not a server bug — the route must return 503,
    not the opaque 500 the default handler gives for a non-RuntimeError."""
    from botocore.exceptions import EndpointConnectionError

    client, captured, _ = upload_client

    def _boom(*a, **k):
        raise EndpointConnectionError(endpoint_url="minio://stub")

    monkeypatch.setattr(minio_client, "upload_bytes", _boom, raising=True)

    resp = _post(client)

    assert resp.status_code == 503, resp.text
    assert "object store" in resp.json()["detail"]["message"]
    # The object never made it to the queue.
    assert captured == {}


def test_missing_object_store_credentials_name_the_settings_to_set(
    upload_client, monkeypatch
):
    """SystemConfig advertises MinIO but this process has none of its
    credentials: a typed 503 naming the settings to set, before any write."""
    client, captured, _ = upload_client
    monkeypatch.setattr(minio_client, "upload_bytes", _REAL_UPLOAD_BYTES)
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", "uploads")
    for name in ("MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)

    resp = _post(client)

    assert resp.status_code == 503, resp.text
    assert resp.json() == {
        "detail": {
            "error": "object_store_unconfigured",
            "message": (
                "The object store is advertised but this runtime is missing one "
                "of MINIO_DEFAULT_BUCKET, MINIO_ENDPOINT, MINIO_ACCESS_KEY and "
                "MINIO_SECRET_KEY; enable minio in the chart values or set them."
            ),
            "failure": "RuntimeError",
            "tenant_id": "acme:acme",
        }
    }
    assert captured == {}


def test_redis_outage_during_enqueue_returns_503(upload_client, monkeypatch):
    """The object uploaded but Redis is unreachable while enqueueing — a
    retryable outage, not a 500. A retry re-enqueues idempotently."""
    from redis.exceptions import ConnectionError as RedisConnectionError

    client, _captured, _ = upload_client

    async def _boom(redis, **kwargs):
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr(submit_api, "enqueue_ingestion", _boom, raising=True)

    resp = _post(client)

    assert resp.status_code == 503, resp.text
    assert "queue" in resp.json()["detail"]["message"]


@pytest.mark.parametrize(
    "profile",
    ["   ", "missing-video-profile", _STRATEGYLESS_DOCUMENT_PROFILE],
)
def test_invalid_explicit_profile_rejected_before_side_effects(upload_client, profile):
    """An invalid explicit profile is rejected before bytes or jobs are written.

    Invalid means blank, absent from the catalog, or configured with no usable
    strategies — in any modality. It does not mean "not video"."""
    client, captured, state = upload_client

    resp = _post(client, data={"profile": profile})

    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"] == (
        "profile must name a configured profile with usable strategies"
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


_VIDEO_SUFFIXES = ".avi, .mkv, .mov, .mp4, .webm"


@pytest.mark.parametrize(
    ("filename", "profile", "detail"),
    [
        (
            "zephyr_kangaroo.txt",
            None,
            "zephyr_kangaroo.txt is a .txt file; profile 'document_pdf_pages' "
            "ingests PDF files (.pdf).",
        ),
        (
            "zephyr_kangaroo.xyz",
            None,
            "zephyr_kangaroo.xyz is a .xyz file, which no content type reads; "
            "name a profile that ingests it.",
        ),
        (
            "zephyr_kangaroo",
            None,
            "zephyr_kangaroo has no file extension, which no content type reads; "
            "name a profile that ingests it.",
        ),
        (
            "frame.png",
            _EXPLICIT_PROFILE,
            "frame.png is a .png file; profile 'explicit_video_frames' ingests "
            f"video files ({_VIDEO_SUFFIXES}).",
        ),
        (
            "clip.mp4",
            _TEXT_DOCUMENT_PROFILE,
            "clip.mp4 is a .mp4 file; profile 'document_text_files' ingests "
            "document files (.doc, .docx, .md, .pdf, .rtf, .txt).",
        ),
        (
            "notes",
            _TEXT_DOCUMENT_PROFILE,
            "notes has no file extension; profile 'document_text_files' ingests "
            "document files (.doc, .docx, .md, .pdf, .rtf, .txt).",
        ),
        (
            "paper.txt",
            _PDF_DOCUMENT_PROFILE,
            "paper.txt is a .txt file; profile 'document_pdf_pages' ingests PDF "
            "files (.pdf).",
        ),
        (
            "clip.mp4",
            _AUDIO_FILE_PROFILE,
            "clip.mp4 is a .mp4 file; profile 'audio_files' ingests audio files "
            "(.aac, .flac, .m4a, .mp3, .ogg, .wav, .wma).",
        ),
        (
            "song.mp3",
            _IMAGE_FILE_PROFILE,
            "song.mp3 is a .mp3 file; profile 'image_files' ingests image files "
            "(.bmp, .jpeg, .jpg, .png, .tiff, .webp).",
        ),
        (
            "main.go",
            _CODE_PROFILE,
            "main.go is a .go file; profile 'python_code' ingests source files (.py).",
        ),
    ],
)
def test_a_file_the_profile_does_not_ingest_is_refused_before_side_effects(
    upload_client, filename, profile, detail
):
    """The profile's segmentation decides what its pipeline can read; any
    other file is refused at upload with the reason, before its bytes reach
    the object store or a job reaches the queue."""
    client, captured, state = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": (filename, b"zephyr the kangaroo", "text/plain")},
        data={"tenant_id": "acme:acme", **({"profile": profile} if profile else {})},
    )

    assert (resp.status_code, resp.json()) == (400, {"detail": detail})
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


@pytest.mark.parametrize(
    ("filename", "profile"),
    [
        ("CLIP.MP4", None),
        ("dusk.webm", None),
        ("notes.md", _TEXT_DOCUMENT_PROFILE),
        ("paper.pdf", _PDF_DOCUMENT_PROFILE),
        ("song.mp3", _AUDIO_FILE_PROFILE),
        ("frame.PNG", _IMAGE_FILE_PROFILE),
        ("main.py", _CODE_PROFILE),
    ],
)
def test_a_file_the_profile_ingests_is_queued_under_its_name(
    upload_client, filename, profile
):
    client, captured, state = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": (filename, b"content", "application/octet-stream")},
        data={"tenant_id": "acme:acme", **({"profile": profile} if profile else {})},
    )

    assert resp.status_code == 200, resp.text
    assert (resp.json()["filename"], captured["filename"]) == (filename, filename)
    assert captured["profile"] == (profile or _TENANT_DEFAULT_PROFILE)
    assert [kwargs["filename"] for _, kwargs in state["uploads"]] == [filename]


@pytest.mark.parametrize(
    ("filename", "profile"),
    [
        ("CLIP.MP4", _TENANT_DEFAULT_PROFILE),
        ("frame.PNG", _IMAGE_FILE_PROFILE),
        ("photo.jpeg", _IMAGE_FILE_PROFILE),
        ("paper.pdf", _PDF_DOCUMENT_PROFILE),
    ],
)
def test_an_upload_naming_no_profile_goes_to_its_types_default(
    upload_client, filename, profile
):
    """The file's suffix picks its content type, and the tenant's default
    profile for that type takes it."""
    client, captured, state = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": (filename, b"content", "application/octet-stream")},
        data={"tenant_id": "acme:acme"},
    )

    assert resp.status_code == 200, resp.text
    assert (captured["filename"], captured["profile"]) == (filename, profile)
    assert [entry["profile"] for entry in state["enqueued"]] == [profile]


def _queued(ingest_id: str, sha: str) -> EnqueueResult:
    return EnqueueResult(
        ingest_id=ingest_id, sha=sha, state="queued", existing=False, final_event=None
    )


def _pages_beside_text(state) -> None:
    state["document_default"] = {
        "profile": _PDF_DOCUMENT_PROFILE,
        "beside": [_TEXT_DOCUMENT_PROFILE],
    }
    state["results"] = {
        _PDF_DOCUMENT_PROFILE: _queued("ing-pages", "sha-pages"),
        _TEXT_DOCUMENT_PROFILE: _queued("ing-text", "sha-text"),
    }


def test_a_pdf_is_indexed_under_the_document_default_and_the_profile_beside_it(
    upload_client,
):
    """One stored object, one ingest per default document profile that reads a
    PDF; the reply leads with the default's ingest and lists the other."""
    client, _, state = upload_client
    _pages_beside_text(state)

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("paper.pdf", b"content", "application/pdf")},
        data={"tenant_id": "acme:acme"},
    )

    assert resp.status_code == 200, resp.text
    assert [kwargs["filename"] for _, kwargs in state["uploads"]] == ["paper.pdf"]
    assert sorted(
        (entry["profile"], entry["source_url"], entry["filename"])
        for entry in state["enqueued"]
    ) == [
        (_PDF_DOCUMENT_PROFILE, _SOURCE_URL, "paper.pdf"),
        (_TEXT_DOCUMENT_PROFILE, _SOURCE_URL, "paper.pdf"),
    ]
    assert resp.json() == {
        "ingest_id": "ing-pages",
        "sha": "sha-pages",
        "state": "queued",
        "existing": False,
        "filename": "paper.pdf",
        "source_url": _SOURCE_URL,
        "profile": _PDF_DOCUMENT_PROFILE,
        "status": "queued",
        "wait_timed_out": False,
        "beside": [
            {
                "ingest_id": "ing-text",
                "sha": "sha-text",
                "state": "queued",
                "existing": False,
                "filename": "paper.pdf",
                "source_url": _SOURCE_URL,
                "profile": _TEXT_DOCUMENT_PROFILE,
                "status": "queued",
                "wait_timed_out": False,
            }
        ],
    }


def test_a_text_file_goes_only_to_the_document_profile_that_reads_it(upload_client):
    """The page profile renders PDFs alone, so a Markdown file is indexed
    under the text profile beside it."""
    client, _, state = upload_client
    _pages_beside_text(state)

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("notes.md", b"content", "text/markdown")},
        data={"tenant_id": "acme:acme"},
    )

    assert resp.status_code == 200, resp.text
    assert [entry["profile"] for entry in state["enqueued"]] == [_TEXT_DOCUMENT_PROFILE]
    body = resp.json()
    assert (body["profile"], body["ingest_id"], body["beside"]) == (
        _TEXT_DOCUMENT_PROFILE,
        "ing-text",
        [],
    )


def test_a_file_no_default_document_profile_reads_is_refused_before_side_effects(
    upload_client,
):
    client, captured, state = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("notes.md", b"content", "text/markdown")},
        data={"tenant_id": "acme:acme"},
    )

    assert (resp.status_code, resp.json()) == (
        400,
        {
            "detail": (
                f"notes.md is a .md file; profile '{_PDF_DOCUMENT_PROFILE}' "
                "ingests PDF files (.pdf)."
            )
        },
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


def test_a_queue_outage_on_one_profile_fails_the_upload_and_a_retry_finishes_it(
    upload_client,
):
    """The text profile's enqueue fails: the upload answers 503 while the page
    ingest is queued; the retry enqueues both again, idempotently."""
    from redis.exceptions import RedisError

    client, _, state = upload_client
    _pages_beside_text(state)
    state["enqueue_errors"] = {_TEXT_DOCUMENT_PROFILE: RedisError("redis down")}

    def post():
        return client.post(
            "/ingestion/upload",
            files={"file": ("paper.pdf", b"content", "application/pdf")},
            data={"tenant_id": "acme:acme"},
        )

    failed = post()
    state["enqueue_errors"] = {}
    retried = post()

    assert failed.status_code == 503, failed.text
    assert failed.json()["detail"]["error"] == "ingest_queue_unavailable"
    assert retried.status_code == 200, retried.text
    assert sorted(entry["profile"] for entry in state["enqueued"]) == sorted(
        [_PDF_DOCUMENT_PROFILE, _TEXT_DOCUMENT_PROFILE] * 2
    )
    assert [
        (retried.json()["profile"], *(b["profile"] for b in retried.json()["beside"]))
    ] == [(_PDF_DOCUMENT_PROFILE, _TEXT_DOCUMENT_PROFILE)]


def test_a_malformed_beside_list_is_a_configuration_error(upload_client):
    client, _, state = upload_client
    state["document_default"] = {
        "profile": _PDF_DOCUMENT_PROFILE,
        "beside": _TEXT_DOCUMENT_PROFILE,
    }

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("paper.pdf", b"content", "application/pdf")},
        data={"tenant_id": "acme:acme"},
    )

    assert resp.status_code == 503, resp.text
    assert resp.json()["detail"]["error"] == "upload_profile_unusable"
    assert resp.json()["detail"]["message"] == (
        "tenant 'acme:acme' backend.default_profiles.document.beside must be a "
        f"list of profile names, got '{_TEXT_DOCUMENT_PROFILE}'"
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []


@pytest.mark.asyncio
async def test_concurrent_pdf_and_text_uploads_each_reach_their_own_profiles(
    upload_client,
):
    _, _, state = upload_client
    _pages_beside_text(state)
    state["profile_barrier"] = threading.Barrier(2)
    transport = httpx.ASGITransport(app=state["application"])
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        responses = await asyncio.gather(
            *(
                client.post(
                    "/ingestion/upload",
                    files={"file": (name, b"content", "application/octet-stream")},
                    data={"tenant_id": "acme:acme"},
                )
                for name in ("paper.pdf", "notes.md")
            )
        )

    assert [response.status_code for response in responses] == [200, 200]
    assert sorted(
        (entry["filename"], entry["profile"]) for entry in state["enqueued"]
    ) == [
        ("notes.md", _TEXT_DOCUMENT_PROFILE),
        ("paper.pdf", _PDF_DOCUMENT_PROFILE),
        ("paper.pdf", _TEXT_DOCUMENT_PROFILE),
    ]


def test_a_type_without_a_default_profile_is_refused_before_side_effects(
    upload_client,
):
    client, captured, state = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("song.mp3", b"content", "audio/mpeg")},
        data={"tenant_id": "acme:acme"},
    )

    assert (resp.status_code, resp.json()) == (
        400,
        {
            "detail": (
                "No profile specified on the request and tenant 'acme:acme' has "
                "no configured default audio profile."
            )
        },
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


def test_a_default_of_another_type_is_a_configuration_error(upload_client):
    """A photo default that names a video profile is a broken tenant config:
    503 naming the type and the profile, before bytes or jobs are written."""
    client, captured, state = upload_client
    state["image_default"] = _EXPLICIT_PROFILE

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("frame.png", b"content", "image/png")},
        data={"tenant_id": "acme:acme"},
    )

    assert resp.status_code == 503, resp.text
    assert resp.json()["detail"]["error"] == "upload_profile_unusable"
    assert resp.json()["detail"]["message"] == (
        "tenant 'acme:acme' default image profile 'explicit_video_frames' is "
        "missing or has no usable strategies"
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


@pytest.mark.asyncio
async def test_concurrent_uploads_of_two_types_each_take_their_types_default(
    upload_client,
):
    """A photo and a video of one tenant resolve at once (both config reads
    held at a two-party barrier) and each lands in its own type's default."""
    _client, _captured, state = upload_client
    state["profile_barrier"] = threading.Barrier(2)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=state["application"]),
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(
            client.post(
                "/ingestion/upload",
                files={"file": ("dusk.jpg", b"photo-bytes", "image/jpeg")},
                data={"tenant_id": "acme:acme"},
            ),
            client.post(
                "/ingestion/upload",
                files={"file": ("dusk.mp4", b"video-bytes", "video/mp4")},
                data={"tenant_id": "acme:acme"},
            ),
        )

    assert [response.status_code for response in responses] == [200, 200]
    assert sorted(
        (entry["filename"], entry["profile"]) for entry in state["enqueued"]
    ) == [("dusk.jpg", _IMAGE_FILE_PROFILE), ("dusk.mp4", _TENANT_DEFAULT_PROFILE)]
    assert len(set(state["profile_threads"])) == 2


def test_a_profile_without_segmentation_is_refused_before_side_effects(
    upload_client,
):
    client, captured, state = upload_client

    resp = _post(client, data={"profile": _UNSEGMENTED_PROFILE})

    assert (resp.status_code, resp.json()) == (
        422,
        {
            "detail": (
                "profile 'embedding_only' has no segmentation strategy, so it "
                "ingests no uploaded file"
            )
        },
    )
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


def test_an_empty_profile_field_resolves_the_tenant_default(upload_client):
    """An empty form value is dropped as omitted, not rejected as a blank
    explicit profile; only a non-empty blank value is that."""
    client, captured, _ = upload_client

    resp = _post(client, data={"profile": ""})

    assert resp.status_code == 200, resp.text
    assert captured["profile"] == _TENANT_DEFAULT_PROFILE


def test_a_tenant_without_a_default_video_profile_is_refused_as_search_is(
    upload_client,
):
    """No named profile and no default is a permanent configuration state:
    the same 400 and wording as POST /search, never a retryable 503."""
    client, captured, state = upload_client
    state["tenant_defaults"]["acme:acme"] = None

    resp = _post(client)

    assert resp.status_code == 400, resp.text
    assert resp.json() == {
        "detail": (
            "No profile specified on the request and tenant 'acme:acme' has no "
            "configured default video profile."
        )
    }
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


def test_config_store_outage_precedes_object_and_queue_writes(
    upload_client, monkeypatch
):
    client, captured, state = upload_client

    def _config_down(*, tenant_id, config_manager):
        del tenant_id, config_manager
        raise ConnectionError("configuration store refused the read")

    monkeypatch.setattr(ingestion_router, "get_config", _config_down, raising=False)

    resp = _post(client)

    assert resp.status_code == 503, resp.text
    assert resp.json() == {
        "detail": {
            "error": "upload_profile_unavailable",
            "message": (
                "Upload profile configuration is unavailable for tenant "
                "'acme:acme'; retry."
            ),
            "failure": "ConnectionError",
            "tenant_id": "acme:acme",
        }
    }
    assert "refused the read" not in resp.text
    assert state["uploads"] == []
    assert state["enqueued"] == []
    assert captured == {}


@pytest.mark.asyncio
async def test_concurrent_tenants_resolve_independent_defaults(upload_client):
    _client, _captured, state = upload_client
    state["tenant_defaults"] = {
        "alpha:alpha": "tenant_video_chunked",
        "beta:beta": "explicit_video_frames",
    }
    state["profile_barrier"] = threading.Barrier(2)
    body = b"identical-video-bytes"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=state["application"]),
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(
            client.post(
                "/ingestion/upload",
                files={"file": ("same.mp4", body, "video/mp4")},
                data={"tenant_id": "alpha"},
            ),
            client.post(
                "/ingestion/upload",
                files={"file": ("same.mp4", body, "video/mp4")},
                data={"tenant_id": "beta"},
            ),
        )

    assert [response.status_code for response in responses] == [200, 200]
    assert {(entry["tenant_id"], entry["profile"]) for entry in state["enqueued"]} == {
        ("alpha:alpha", "tenant_video_chunked"),
        ("beta:beta", "explicit_video_frames"),
    }
    assert {(kwargs["tenant_id"], content) for content, kwargs in state["uploads"]} == {
        ("alpha:alpha", body),
        ("beta:beta", body),
    }
    assert len(set(state["profile_threads"])) == 2


def test_org_id_combined_with_simple_tenant(upload_client):
    """A separately-supplied org_id must combine with a simple tenant_id into
    the canonical org:tenant form, not be silently dropped (which routed the
    upload into the wrong namespace)."""
    client, captured, _ = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("v.mp4", b"video-bytes", "video/mp4")},
        data={"tenant_id": "research", "org_id": "acme"},
    )

    assert resp.status_code == 200, resp.text
    assert captured["tenant_id"] == "acme:research"


def test_org_id_ignored_when_tenant_already_qualified(upload_client):
    """An org_id is ignored when the tenant_id is already org:tenant form."""
    client, captured, _ = upload_client

    resp = client.post(
        "/ingestion/upload",
        files={"file": ("v.mp4", b"video-bytes", "video/mp4")},
        data={"tenant_id": "acme:research", "org_id": "globex"},
    )

    assert resp.status_code == 200, resp.text
    assert captured["tenant_id"] == "acme:research"


def test_profiles_lists_what_an_upload_can_go_to(upload_client):
    """Every profile whose segmentation reads one uploaded file, with that
    kind of file and its suffixes; profiles without usable segmentation are
    left out, and per type the default an upload naming none goes to."""
    from cogniverse_core.common.media import DEFAULT_VIDEO_EXTENSIONS
    from cogniverse_runtime.ingestion.strategies import (
        AUDIO_EXTENSIONS,
        DOCUMENT_EXTENSIONS,
        IMAGE_EXTENSIONS,
    )

    client, _, _ = upload_client

    resp = client.get("/ingestion/profiles", params={"tenant_id": "acme:acme"})

    assert resp.status_code == 200, resp.text
    video = sorted(DEFAULT_VIDEO_EXTENSIONS)

    def entry(name, profile_type, kind, extensions):
        return {
            "name": name,
            "type": profile_type,
            "kind": kind,
            "extensions": sorted(extensions),
        }

    assert resp.json() == {
        "tenant_id": "acme:acme",
        "backend": "vespa",
        "default_profiles": {
            "video": [_TENANT_DEFAULT_PROFILE],
            "image": [_IMAGE_FILE_PROFILE],
            "document": [_PDF_DOCUMENT_PROFILE],
        },
        "profiles": [
            entry(_AUDIO_FILE_PROFILE, "audio", "audio", AUDIO_EXTENSIONS),
            entry(_PDF_DOCUMENT_PROFILE, "document", "PDF", {".pdf"}),
            entry(_TEXT_DOCUMENT_PROFILE, "document", "document", DOCUMENT_EXTENSIONS),
            entry(_EXPLICIT_AUDIO_PROFILE, "audio", "video", video),
            entry(_EXPLICIT_DOCUMENT_PROFILE, "document", "video", video),
            entry(_EXPLICIT_IMAGE_PROFILE, "image", "video", video),
            entry(_EXPLICIT_PROFILE, "video", "video", video),
            entry(_IMAGE_FILE_PROFILE, "image", "image", IMAGE_EXTENSIONS),
            entry(_CODE_PROFILE, "code", "source", {".py"}),
            entry(_TENANT_DEFAULT_PROFILE, "video", "video", video),
        ],
    }


def test_profiles_leaves_out_a_default_that_cannot_take_uploads(upload_client):
    """A video default without segmentation and a photo default naming a
    video profile are both left out; the document default stays."""
    client, _, state = upload_client
    state["tenant_defaults"]["acme:acme"] = _UNSEGMENTED_PROFILE
    state["image_default"] = _EXPLICIT_PROFILE

    resp = client.get("/ingestion/profiles", params={"tenant_id": "acme:acme"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["default_profiles"] == {"document": [_PDF_DOCUMENT_PROFILE]}
    assert _UNSEGMENTED_PROFILE not in [
        profile["name"] for profile in resp.json()["profiles"]
    ]


def test_profiles_lists_the_profiles_beside_a_default_after_it(upload_client):
    client, _, state = upload_client
    _pages_beside_text(state)

    resp = client.get("/ingestion/profiles", params={"tenant_id": "acme:acme"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["default_profiles"] == {
        "video": [_TENANT_DEFAULT_PROFILE],
        "image": [_IMAGE_FILE_PROFILE],
        "document": [_PDF_DOCUMENT_PROFILE, _TEXT_DOCUMENT_PROFILE],
    }


def test_profiles_answers_503_for_a_malformed_beside_list(upload_client):
    client, _, state = upload_client
    state["document_default"] = {
        "profile": _PDF_DOCUMENT_PROFILE,
        "beside": _TEXT_DOCUMENT_PROFILE,
    }

    resp = client.get("/ingestion/profiles", params={"tenant_id": "acme:acme"})

    assert resp.status_code == 503, resp.text
    assert resp.json() == {
        "detail": (
            "tenant 'acme:acme' backend.default_profiles.document.beside must be "
            f"a list of profile names, got '{_TEXT_DOCUMENT_PROFILE}'"
        )
    }


def test_profiles_refuses_a_malformed_tenant(upload_client):
    client, _, _ = upload_client

    resp = client.get("/ingestion/profiles", params={"tenant_id": "a:b:c"})

    assert resp.status_code == 400
    assert resp.json() == {
        "detail": "Invalid tenant_id format: a:b:c. Expected 'org:tenant' with "
        "single colon"
    }


def test_profiles_answers_503_when_the_config_store_is_down(upload_client):
    client, _, _ = upload_client
    application = client.app
    broken = MagicMock()
    broken.get_system_config.side_effect = ConnectionError("config store down")
    application.dependency_overrides[ingestion_router.get_config_manager_dependency] = (
        lambda: broken
    )

    resp = client.get("/ingestion/profiles", params={"tenant_id": "acme:acme"})

    assert resp.status_code == 503
    assert resp.json() == {
        "detail": {
            "error": "upload_profile_unavailable",
            "message": "Upload profile configuration is unavailable for tenant "
            "'acme:acme'; retry.",
            "failure": "ConnectionError",
            "tenant_id": "acme:acme",
        }
    }


async def test_concurrent_profile_listings_each_name_their_tenants_default(
    upload_client,
):
    """Both listings read their tenant's config at once (a two-party barrier
    inside the config read) and each answers its own tenant's default."""
    _client, _captured, state = upload_client
    state["tenant_defaults"] = {
        "alpha:alpha": _TENANT_DEFAULT_PROFILE,
        "beta:beta": _EXPLICIT_PROFILE,
    }
    state["profile_barrier"] = threading.Barrier(2)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=state["application"]),
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(
            client.get("/ingestion/profiles", params={"tenant_id": "alpha:alpha"}),
            client.get("/ingestion/profiles", params={"tenant_id": "beta:beta"}),
        )

    assert [
        (
            response.status_code,
            response.json()["tenant_id"],
            response.json()["default_profiles"],
        )
        for response in responses
    ] == [
        (
            200,
            "alpha:alpha",
            {
                "video": [_TENANT_DEFAULT_PROFILE],
                "image": [_IMAGE_FILE_PROFILE],
                "document": [_PDF_DOCUMENT_PROFILE],
            },
        ),
        (
            200,
            "beta:beta",
            {
                "video": [_EXPLICIT_PROFILE],
                "image": [_IMAGE_FILE_PROFILE],
                "document": [_PDF_DOCUMENT_PROFILE],
            },
        ),
    ]
    assert len(set(state["profile_threads"])) == 2
