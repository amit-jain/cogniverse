"""A segment whose embedding service fails leaves the rest of the video indexed.

The real pipeline segments a real video, embeds each segment through a
test-owned EmbeddingGemma 2 endpoint (OpenAI-compatible ``/v1/embeddings``)
and feeds the session's Vespa; the ingest worker publishes the terminal state
to a test-owned Redis. The endpoint answers each segment with a vector of its
own and answers 503 for the segment a test names.

A video without an audio stream runs through the same pipeline against the
served EmbeddingGemma 2 and voice detector.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
import requests
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from cogniverse_core.common.models.model_loaders import (
    ModelLoaderFactory,
    _extract_audio_wav_b64,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.ingestion.pipeline import PipelineConfig, VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    embedding_generator_impl,
)
from cogniverse_runtime.ingestion_worker import idempotency, queue
from cogniverse_runtime.ingestion_worker.submit_api import enqueue_ingestion
from cogniverse_runtime.ingestion_worker.worker import WorkerConfig, _process_job
from cogniverse_runtime.task_events import TaskEventStore
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

PROFILE = "video_embeddinggemma2_sv_chunk_6s"
REPO = Path(__file__).resolve().parents[3]
VIDEO = REPO / "tests" / "system" / "resources" / "videos" / "v_-D1gdv_gQyw.mp4"
SCHEMAS_DIR = REPO / "configs" / "schemas"
DIM = get_inference_service_spec("vllm_omni_embed").output_dimension
FAILING_SEGMENT = 2


def _segment_vector(index: int) -> np.ndarray:
    vector = np.full(DIM, 0.01, dtype=np.float64)
    vector[index] = 1.0
    return vector / np.linalg.norm(vector)


@contextmanager
def _omni_endpoint(*, fail_segment: int, failures: int | None, status: int = 503):
    """An EmbeddingGemma 2 endpoint. Segments are told apart by their audio
    and numbered in the order they first arrive, which is segment order.
    Segment ``fail_segment`` gets ``status`` for its first ``failures``
    requests (every request when ``failures`` is None); every other request
    gets the segment's own vector. Yields the URL and the requests per
    segment."""
    failure_status = status
    order: dict[str, int] = {}
    requests_per_segment: dict[int, int] = {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            (audio,) = [
                part["input_audio"]["data"]
                for part in body["messages"][0]["content"]
                if part["type"] == "input_audio"
            ]
            key = hashlib.sha256(audio.encode()).hexdigest()
            with lock:
                segment = order.setdefault(key, len(order))
                seen = requests_per_segment.get(segment, 0) + 1
                requests_per_segment[segment] = seen
            if segment == fail_segment and (failures is None or seen <= failures):
                status, payload = failure_status, {"error": "omni embed overloaded"}
            else:
                status = 200
                payload = {"data": [{"embedding": _segment_vector(segment).tolist()}]}
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests_per_segment
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest_asyncio.fixture
async def job_redis(monkeypatch):
    name = f"ingestion-partial-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            "127.0.0.1::6379",
            "redis:7.4-alpine",
        ],
        check=True,
        capture_output=True,
    )
    client = None
    try:
        port = (
            subprocess.check_output(["docker", "port", name, "6379"], text=True)
            .strip()
            .rsplit(":", 1)[1]
        )
        monkeypatch.setenv("REDIS_URL", f"redis://127.0.0.1:{port}")
        client = Redis.from_url(f"redis://127.0.0.1:{port}", decode_responses=True)
        for _ in range(100):
            try:
                if await client.ping():
                    break
            except RedisConnectionError:
                pass
            await asyncio.sleep(0.05)
        else:
            pytest.fail("test Redis did not become ready")
        yield client
    finally:
        if client:
            await client.aclose()
        subprocess.run(["docker", "rm", "-f", name], check=True, capture_output=True)


def _pipeline(
    shared_vespa,
    tenant: str,
    endpoint: str,
    *,
    transcribe_audio: bool = False,
    voice_endpoint: str = "http://127.0.0.1:9",
) -> VideoIngestionPipeline:
    """The production pipeline for the shipped EmbeddingGemma 2 chunk profile,
    its embedding service resolved to ``endpoint`` as the runtime resolves it."""
    config_manager = make_config_manager(
        shared_vespa,
        inference_service_urls={
            "vllm_omni_embed": endpoint,
            "vllm_asr": "http://127.0.0.1:9",
            "clap_embed": voice_endpoint,
        },
    )
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=PROFILE,
        config_manager=config_manager,
    )
    shipped = json.loads((REPO / "configs" / "config.json").read_text())
    return VideoIngestionPipeline(
        tenant_id=tenant,
        schema_name=PROFILE,
        config=PipelineConfig(
            extract_keyframes=False,
            transcribe_audio=transcribe_audio,
            generate_descriptions=False,
            generate_embeddings=True,
        ),
        app_config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
                "profiles": {PROFILE: shipped["backend"]["profiles"][PROFILE]},
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


async def _run_job(redis, pipeline: VideoIngestionPipeline):
    config = WorkerConfig()
    config.consumer_id = "partial-segments"
    config.job_deadline_s = 600
    submitted = await enqueue_ingestion(
        redis,
        task_events=TaskEventStore(redis),
        source_url=VIDEO.as_uri(),
        filename=VIDEO.name,
        profile=PROFILE,
        tenant_id=pipeline.tenant_id,
    )
    await queue.ensure_consumer_group(redis, config.consumer_group)
    jobs = await queue.claim(
        redis,
        config.consumer_group,
        config.consumer_id,
        terminal_ttl_seconds=config.idempotency_ttl,
        count=1,
    )
    assert [job.ingest_id for job in jobs] == [submitted.ingest_id]

    async def process(job):
        return await pipeline.process_video_async_with_strategies(VIDEO)

    await _process_job(redis, jobs[0], config, processor=process)
    events = await redis.xrange(f"ingest:status:{submitted.ingest_id}")
    return submitted, [json.loads(fields["data"]) for _, fields in events]


def _stored_documents(shared_vespa, tenant: str, video_id: str) -> dict[str, dict]:
    """Every document the tenant's schema holds for ``video_id``: id → its
    fields, read back from the document itself."""
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    schema = schema_full_name(PROFILE, tenant)
    response = requests.post(
        f"{base}/search/",
        json={
            "yql": f'select * from {schema} where video_id contains "{video_id}"',
            "hits": 100,
        },
        timeout=30,
    )
    assert response.status_code == 200, response.text
    root = response.json()["root"]
    assert "errors" not in root, root
    stored = {}
    for hit in root.get("children", []):
        _, namespace, doctype, _, docid = hit["id"].split(":", 4)
        document = requests.get(
            f"{base}/document/v1/{namespace}/{doctype}/docid/{docid}",
            params={"format.tensors": "short-value"},
            timeout=30,
        )
        assert document.status_code == 200, document.text
        stored[docid] = document.json()["fields"]
    return stored


def _stored_vectors(
    shared_vespa, tenant: str, video_id: str = VIDEO.stem
) -> dict[str, np.ndarray]:
    return {
        docid: np.asarray(fields["embedding"], dtype=np.float64)
        for docid, fields in _stored_documents(shared_vespa, tenant, video_id).items()
    }


def _segment_ids(count: int) -> list[str]:
    return [f"{VIDEO.stem}_seg_{index}" for index in range(count)]


@pytest.mark.asyncio
async def test_a_failing_segment_ends_partial_and_the_others_are_indexed(
    shared_vespa, job_redis
):
    tenant = f"partial{uuid.uuid4().hex[:8]}:unit"
    with _omni_endpoint(fail_segment=FAILING_SEGMENT, failures=None) as (
        endpoint,
        calls,
    ):
        pipeline = _pipeline(shared_vespa, tenant, endpoint)
        submitted, events = await _run_job(job_redis, pipeline)

    segments = len(calls)
    failed_id = f"{VIDEO.stem}_seg_{FAILING_SEGMENT}"
    # The failing segment is attempted twice; every other segment once.
    assert calls == {
        index: 2 if index == FAILING_SEGMENT else 1 for index in range(segments)
    }
    assert segments == 4
    stored = _stored_vectors(shared_vespa, tenant)
    assert sorted(stored) == [i for i in _segment_ids(segments) if i != failed_id]
    for index, doc_id in enumerate(_segment_ids(segments)):
        if doc_id == failed_id:
            continue
        np.testing.assert_allclose(stored[doc_id], _segment_vector(index), atol=1e-6)
        assert float(np.abs(stored[doc_id]).sum()) != 0.0

    assert [event["state"] for event in events] == ["queued", "running", "partial"]
    terminal = events[-1]
    assert terminal["error_type"] == "PartialIngestion"
    assert terminal["error"] == (
        f"embedding stage fed {segments - 1} of {segments} documents; 1 segment failed"
    )
    (segment_error,) = terminal["result"]["segment_errors"]
    assert (segment_error["segment_id"], segment_error["error_type"]) == (
        failed_id,
        "HTTPError",
    )
    assert segment_error["error"].startswith(
        f"Time segment embedding failed for {VIDEO.name}: "
        f"InferenceServiceUnavailableError: vllm_omni_embed at {endpoint} "
        'failed (503): {"error": "omni embed overloaded"}'
    )
    assert terminal["result"]["documents_fed"] == segments - 1
    # A partial ingest is not recorded as done, so the same bytes ingest again.
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None


@pytest.mark.asyncio
async def test_a_segment_that_fails_once_is_retried_and_the_run_completes(
    shared_vespa, job_redis
):
    tenant = f"retry{uuid.uuid4().hex[:8]}:unit"
    with _omni_endpoint(fail_segment=FAILING_SEGMENT, failures=1) as (
        endpoint,
        calls,
    ):
        pipeline = _pipeline(shared_vespa, tenant, endpoint)
        submitted, events = await _run_job(job_redis, pipeline)

    assert calls == {0: 1, 1: 1, 2: 2, 3: 1}
    stored = _stored_vectors(shared_vespa, tenant)
    assert sorted(stored) == _segment_ids(4)
    for index, doc_id in enumerate(_segment_ids(4)):
        np.testing.assert_allclose(stored[doc_id], _segment_vector(index), atol=1e-6)
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert events[-1]["result"]["documents_fed"] == 4
    assert "segment_errors" not in events[-1]["result"]
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) == (
        submitted.ingest_id
    )


@pytest.mark.asyncio
async def test_a_rejected_segment_is_not_retried(shared_vespa, job_redis):
    """A 4xx is the request's fault: the segment fails at its first attempt."""
    tenant = f"reject{uuid.uuid4().hex[:8]}:unit"
    with _omni_endpoint(fail_segment=FAILING_SEGMENT, failures=None, status=400) as (
        endpoint,
        calls,
    ):
        pipeline = _pipeline(shared_vespa, tenant, endpoint)
        _, events = await _run_job(job_redis, pipeline)

    assert calls == {0: 1, 1: 1, 2: 1, 3: 1}
    assert sorted(_stored_vectors(shared_vespa, tenant)) == [
        f"{VIDEO.stem}_seg_{index}" for index in (0, 1, 3)
    ]
    assert events[-1]["state"] == "partial"
    (segment_error,) = events[-1]["result"]["segment_errors"]
    assert (segment_error["segment_id"], segment_error["error_type"]) == (
        f"{VIDEO.stem}_seg_{FAILING_SEGMENT}",
        "ValueError",
    )


@pytest.mark.asyncio
async def test_a_video_without_audio_is_indexed_from_its_frames(
    shared_vespa, remote_inference, tmp_path
):
    """Every chunk of a video with no audio stream is indexed with the vector
    of its frames and an empty transcript. The speech service is a dead port:
    there is nothing to transcribe, so it is not asked."""
    silent = tmp_path / "screen_recording.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0"]
        + ["-c", "copy", str(silent)],
        check=True,
    )
    omni = remote_inference.resolve("vllm_omni_embed").base_url
    tenant = f"silent{uuid.uuid4().hex[:8]}:unit"
    pipeline = _pipeline(
        shared_vespa,
        tenant,
        omni,
        transcribe_audio=True,
        voice_endpoint=remote_inference.resolve("clap_embed").base_url,
    )

    result = await pipeline.process_video_async_with_strategies(silent)

    assert (result["status"], result["results"]["transcript"]["full_text"]) == (
        "completed",
        "",
    ), result
    embeddings = result["results"]["embeddings"]
    assert (embeddings["documents_fed"], embeddings["errors"]) == (4, [])
    stored = _stored_documents(shared_vespa, tenant, silent.stem)
    assert sorted(stored) == [f"{silent.stem}_seg_{index}" for index in range(4)]
    # Vespa leaves a string field holding "" out of the document it returns.
    assert ["audio_transcript" in fields for fields in stored.values()] == [False] * 4

    # The original clip has audio, so a profile that sends frames only gives
    # the vectors its silent copy must be stored with.
    frames_only = ModelLoaderFactory.create_loader(
        "google/embeddinggemma-2",
        {
            "model_loader": "embeddinggemma2",
            "remote_inference_url": omni,
            "modalities": ["video"],
        },
    ).load_model()[0]
    assert {
        docid: round(
            float(
                np.asarray(fields["embedding"], dtype=np.float32)
                @ frames_only.process_video_segment(
                    VIDEO, fields["start_time"], fields["end_time"]
                )["embeddings_np"]
            ),
            4,
        )
        for docid, fields in stored.items()
    } == dict.fromkeys(stored, 1.0)


OTHER_VIDEO = VIDEO.with_name("v_-6dz6tBH77I.mp4")
SPANS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]


def test_concurrent_videos_on_one_generator_keep_their_own_failures(shared_vespa):
    """Two videos embedded at once by one generator, as a pipeline's
    concurrent videos are: both are in flight together (a barrier holds each
    video's first request until the other's arrives), one segment of the
    first fails on both its attempts, and each run reports exactly its own
    failures and feeds exactly its own vectors."""
    videos = [VIDEO, OTHER_VIDEO]
    index_of = {
        hashlib.sha256(
            _extract_audio_wav_b64(video, start, end).encode()
        ).hexdigest(): number * len(SPANS) + position
        for number, video in enumerate(videos)
        for position, (start, end) in enumerate(SPANS)
    }
    failing = 1  # the first video's second segment
    first_requests = threading.Barrier(2, timeout=60)
    requests_per_index: dict[int, int] = {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            (audio,) = [
                part["input_audio"]["data"]
                for part in body["messages"][0]["content"]
                if part["type"] == "input_audio"
            ]
            index = index_of[hashlib.sha256(audio.encode()).hexdigest()]
            with lock:
                requests_per_index[index] = requests_per_index.get(index, 0) + 1
            if index % len(SPANS) == 0:
                first_requests.wait()
            if index == failing:
                status, payload = 503, {"error": "omni embed overloaded"}
            else:
                status = 200
                payload = {"data": [{"embedding": _segment_vector(index).tolist()}]}
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    tenant = f"concurrent{uuid.uuid4().hex[:8]}:unit"
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        config_manager = make_config_manager(shared_vespa)
        deploy_tenant_schema(
            shared_vespa,
            tenant_id=tenant,
            base_schema_name=PROFILE,
            config_manager=config_manager,
        )
        backend = BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id=tenant,
            config={
                "backend": {
                    "url": "http://localhost",
                    "port": shared_vespa["http_port"],
                    "config_port": shared_vespa["config_port"],
                }
            },
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
        )
        shipped = json.loads((REPO / "configs" / "config.json").read_text())
        generator = embedding_generator_impl.EmbeddingGeneratorImpl(
            {
                **shipped["backend"]["profiles"][PROFILE],
                "remote_inference_url": endpoint,
            },
            backend_client=backend,
        )

        def run(video: Path):
            return generator.generate_embeddings(
                {
                    "video_id": video.stem,
                    "video_path": str(video),
                    "segments": [
                        {"start_time": start, "end_time": end} for start, end in SPANS
                    ],
                },
                Path("/tmp"),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(run, videos)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)

    assert requests_per_index == {0: 1, 1: 2, 2: 1, 3: 1, 4: 1, 5: 1}
    assert [(f["segment_id"], f["error_type"]) for f in first.errors] == [
        (f"{VIDEO.stem}_seg_1", "HTTPError")
    ]
    assert (first.documents_fed, second.documents_fed, second.errors) == (2, 3, [])
    stored = _stored_vectors(shared_vespa, tenant)
    assert sorted(stored) == [f"{VIDEO.stem}_seg_{i}" for i in (0, 2)]
    for position in (0, 2):
        np.testing.assert_allclose(
            stored[f"{VIDEO.stem}_seg_{position}"],
            _segment_vector(position),
            atol=1e-6,
        )
    other = _stored_vectors(shared_vespa, tenant, video_id=OTHER_VIDEO.stem)
    assert sorted(other) == [f"{OTHER_VIDEO.stem}_seg_{i}" for i in range(3)]
    for position in range(3):
        np.testing.assert_allclose(
            other[f"{OTHER_VIDEO.stem}_seg_{position}"],
            _segment_vector(len(SPANS) + position),
            atol=1e-6,
        )
