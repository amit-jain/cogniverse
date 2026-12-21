"""End-to-end test for the ingestion_worker path.

Real Redis 7.4 container, real ``status_api`` SSE + snapshot routes
(via httpx.ASGITransport), real worker async-task in the same process
calling ``enqueue_ingestion`` to exercise the full submit → claim →
ack chain. The pipeline itself is stubbed via the injectable
``processor`` argument since the existing pipeline integration tests
cover that side; this file is about the queue + worker + status-stream
contract.

Catches the bug where any one of {idempotency, backpressure, queue,
status stream, SSE replay, terminal cleanup} drifts away from what
the others expect — none reachable by mocking a single layer.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import socket
import subprocess
import time
import uuid

import httpx
import pytest
from fastapi import FastAPI

from cogniverse_core.redis_client import close_redis, get_redis
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
from cogniverse_runtime.ingestion_worker import queue
from cogniverse_runtime.ingestion_worker import status_api as ingest_status
from cogniverse_runtime.ingestion_worker.queue import IngestJob
from cogniverse_runtime.ingestion_worker.submit_api import (
    BackpressureError,
    enqueue_ingestion,
)
from cogniverse_runtime.ingestion_worker.worker import (
    WorkerConfig,
    _claim_loop,
    _without_local_paths,
)
from cogniverse_runtime.task_events import TaskEventStore

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

CONTAINER_NAME = "redis-ingestion-v2-e2e"
UPLOAD_NAME = "Zephyr Kangaroo.mp4"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def redis_container():
    port = _free_port()
    machine = platform.machine().lower()
    docker_platform = (
        "linux/arm64" if machine in ("arm64", "aarch64") else "linux/amd64"
    )
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{port}:6379",
            "--platform",
            docker_platform,
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start Redis: {result.stderr}")

    deadline = time.time() + 30
    while time.time() < deadline:
        ping = subprocess.run(
            ["docker", "exec", CONTAINER_NAME, "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if ping.stdout.strip() == "PONG":
            break
        time.sleep(0.5)
    else:
        subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
        pytest.fail("Redis did not become ready within 30s")

    try:
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)


@pytest.fixture
async def env_redis(redis_container, monkeypatch):
    monkeypatch.setenv("REDIS_URL", redis_container)
    monkeypatch.setenv("INGEST_QUEUE_DEPTH_LIMIT", "100")
    monkeypatch.setenv("INGEST_PER_TENANT_CONCURRENCY", "5")
    monkeypatch.setenv("INGEST_IDEMPOTENCY_TTL_SECONDS", "60")
    await close_redis()
    redis = await get_redis(redis_container)
    await redis.flushdb()
    yield redis
    await close_redis()


@pytest.fixture
def app(env_redis):
    """FastAPI app with the status_api router mounted at the production
    prefix (``/ingestion``) so URLs match what main.py wires."""
    application = FastAPI()
    application.include_router(ingest_status.router, prefix="/ingestion")
    return application


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _stub_processor(job: IngestJob) -> dict:
    """Fake pipeline that just succeeds with a small result. Adds a
    short await so the queue claim path actually has to wait for the
    coroutine to finish (regression guard for cleanup ordering)."""
    await asyncio.sleep(0.05)
    return {
        "video_id": job.ingest_id,
        "schema_name": job.profile,
        "tenant_id": job.tenant_id,
        "results": {"keyframes": {"keyframes": [{"id": 0}, {"id": 1}]}},
    }


async def _failing_processor(job: IngestJob) -> dict:
    raise RuntimeError(f"intentional failure for {job.ingest_id}")


async def _failed_envelope_processor(job: IngestJob) -> dict:
    """The REAL failure shape: ``process_video_async`` catches its own errors
    and RETURNS ``status='failed'`` rather than raising. The worker must treat
    this as a failure, not success."""
    await asyncio.sleep(0.05)
    return {
        "video_id": job.ingest_id,
        "status": "failed",
        "error": "embedding model OOM",
        "error_type": "ContentProcessingError",
        "results": {},
    }


async def _explicit_embedding_error_processor(job: IngestJob) -> dict:
    processing_results = {
        "embeddings": {"error": "Embedding generator not initialized"}
    }
    status, error, errors = VideoIngestionPipeline._embedding_run_status(
        processing_results
    )
    return {
        "video_id": job.ingest_id,
        "status": status,
        "error": error,
        "errors": errors,
        "results": processing_results,
    }


# Where the worker's media locator caches a localised upload.
LOCAL_COPY = (
    "/tmp/cogniverse-media-cache/acme/main/media/ee/"
    "92b0110dcf3b0b826163ab466348cdba72fc24f1fc162672bec1fe97091d408f.txt"
)
LOCAL_NAME = LOCAL_COPY.rsplit("/", 1)[1]


async def _local_path_failure_processor(job: IngestJob) -> dict:
    """The pipeline's own failure envelope for a file ffmpeg cannot read,
    which names the localised copy on the worker's disk."""
    return {
        "video_id": job.ingest_id,
        "status": "failed",
        "error": (
            "Required transcription failed: [Errno 1094995529] Invalid data "
            f"found when processing input: '{LOCAL_COPY}' (Context: "
            f"content_path={LOCAL_COPY}, stage=transcription, "
            "profile=video_embeddinggemma2_sv_chunk_30s)"
        ),
        "errors": [
            {
                "segment_id": f"{job.ingest_id}_seg_0",
                "error_type": "CalledProcessError",
                "error": f"ffmpeg could not open {LOCAL_COPY}",
            }
        ],
        "results": {},
    }


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (
            "ffmpeg: /var/lib/cogniverse/scratch/job-7/audio.wav: No such file",
            "ffmpeg: audio.wav: No such file",
        ),
        ("open('/tmp/x/frame_0001.jpg') failed", "open('frame_0001.jpg') failed"),
        (
            "GET http://asr.cogniverse:9000/v1/audio/transcriptions -> 503",
            "GET http://asr.cogniverse:9000/v1/audio/transcriptions -> 503",
        ),
        (
            "object s3://media/acme:main/clip.mp4 missing",
            "object s3://media/acme:main/clip.mp4 missing",
        ),
        ("ratio 3/4 of segments failed", "ratio 3/4 of segments failed"),
        ("/healthz answered 500", "/healthz answered 500"),
    ],
)
def test_an_error_loses_local_paths_and_keeps_urls(error, shown):
    assert _without_local_paths(error) == shown


async def _spawn_worker(
    redis_url: str, processor
) -> tuple[asyncio.Task, asyncio.Event]:
    """Start the claim loop as a background task. Returns the task +
    the stop-event the test should set in cleanup."""
    stop = asyncio.Event()
    config = WorkerConfig()
    config.claim_block_ms = 200  # short block so shutdown is snappy
    redis = await get_redis(redis_url)
    task = asyncio.create_task(_claim_loop(redis, config, stop, processor=processor))
    return task, stop


async def _wait_for_state(
    redis, ingest_id: str, target_state: str, timeout_s: float = 30.0
) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        events = await queue.read_status_since(redis, ingest_id)
        for _, ev in events:
            if ev.get("state") == target_state:
                return ev
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Did not see state={target_state!r} for {ingest_id} within {timeout_s}s; "
        f"events: {[ev for _, ev in events]}"
    )


class TestEnqueueAndWorker:
    """Full path: enqueue_ingestion → queue → worker → status events."""

    @pytest.mark.asyncio
    async def test_submit_runs_through_worker_to_complete(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(redis_container, _stub_processor)
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/fake.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            assert result.state == "queued"
            assert result.existing is False

            final = await _wait_for_state(env_redis, result.ingest_id, "complete")
            assert final["result"]["video_id"] == result.ingest_id
            assert final["result"]["keyframes"] == 2

            done = await env_redis.get(f"ingest:done:{result.sha}")
            assert done == result.ingest_id
            inflight = await env_redis.get(f"ingest:by_sha:{result.sha}")
            assert inflight is None
            assert await queue.get_active(env_redis, "acme") == 0
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_resubmit_returns_existing_ingest_id(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(redis_container, _stub_processor)
        try:
            kwargs = dict(
                filename=UPLOAD_NAME,
                source_url="s3://bucket/idem.mp4",
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            first = await enqueue_ingestion(
                env_redis, task_events=TaskEventStore(env_redis), **kwargs
            )
            await _wait_for_state(env_redis, first.ingest_id, "complete")

            second = await enqueue_ingestion(
                env_redis, task_events=TaskEventStore(env_redis), **kwargs
            )
            assert second.existing is True
            assert second.ingest_id == first.ingest_id
            assert second.sha == first.sha

            # ack() XDELs the completed entry and the deduped resubmit
            # enqueues nothing, so the stream holds no live backlog — a
            # duplicate enqueue would show up here as depth 1.
            assert await queue.queue_depth(env_redis) == 0
            pending = await env_redis.xpending(queue.QUEUE_STREAM, "ingestors")
            assert pending["pending"] == 0
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_force_bypasses_idempotency(self, env_redis, redis_container):
        worker_task, stop = await _spawn_worker(redis_container, _stub_processor)
        try:
            kwargs = dict(
                filename=UPLOAD_NAME,
                source_url="s3://bucket/force.mp4",
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            first = await enqueue_ingestion(
                env_redis, task_events=TaskEventStore(env_redis), **kwargs
            )
            await _wait_for_state(env_redis, first.ingest_id, "complete")

            second = await enqueue_ingestion(
                env_redis, task_events=TaskEventStore(env_redis), **kwargs, force=True
            )
            assert second.existing is False
            assert second.ingest_id != first.ingest_id
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_failing_processor_publishes_failed_and_acks(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(redis_container, _failing_processor)
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/bad.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            final = await _wait_for_state(env_redis, result.ingest_id, "failed")
            assert "intentional failure" in final["error"]
            assert final["error_type"] == "RuntimeError"

            assert await env_redis.get(f"ingest:by_sha:{result.sha}") is None
            assert await queue.get_active(env_redis, "acme") == 0
            pending = await env_redis.xpending(queue.QUEUE_STREAM, "ingestors")
            assert pending["pending"] == 0
            # Failed jobs do NOT mark done — re-submit (without force)
            # should re-enqueue, not return existing.
            assert await env_redis.get(f"ingest:done:{result.sha}") is None
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_failed_envelope_publishes_failed_and_skips_mark_done(
        self, env_redis, redis_container
    ):
        """A returned ``status='failed'`` envelope (what the pipeline
        actually emits) must publish ``state='failed'`` and must NOT write the
        idempotency done-record, so a resubmit re-enqueues instead of returning
        the failed run as complete. On the old code the worker treated any
        return as success — published ``complete`` and marked done."""
        worker_task, stop = await _spawn_worker(
            redis_container, _failed_envelope_processor
        )
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/oom.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            final = await _wait_for_state(env_redis, result.ingest_id, "failed")
            assert final["state"] == "failed"
            assert "embedding model OOM" in final["error"]
            assert final["error_type"] == "IngestPipelineError"

            # No success terminal event was ever published for this run.
            events = [
                ev
                for _, ev in await queue.read_status_since(env_redis, result.ingest_id)
            ]
            assert not any(ev.get("state") == "complete" for ev in events)

            # Failed run is NOT marked done, and inflight is cleared + acked.
            assert await env_redis.get(f"ingest:done:{result.sha}") is None
            assert await env_redis.get(f"ingest:by_sha:{result.sha}") is None
            assert await queue.get_active(env_redis, "acme") == 0
            pending = await env_redis.xpending(queue.QUEUE_STREAM, "ingestors")
            assert pending["pending"] == 0

            # Resubmit (no force) must re-enqueue, not dedupe to the failed run.
            second = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/oom.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            assert second.existing is False
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_embedding_error_reaches_exact_failed_terminal_event(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(
            redis_container, _explicit_embedding_error_processor
        )
        try:
            submission = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/missing-generator.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
                wait=True,
                wait_timeout=10,
            )

            assert submission.state == "failed"
            assert submission.final_event == {
                "state": "failed",
                "ingest_id": submission.ingest_id,
                "error": (
                    "embedding stage failed: Embedding generator not initialized"
                ),
                "error_type": "IngestPipelineError",
            }

            events = [
                event
                for _, event in await queue.read_status_since(
                    env_redis, submission.ingest_id
                )
            ]
            assert [event["state"] for event in events] == [
                "queued",
                "running",
                "failed",
            ]
            assert await env_redis.get(f"ingest:done:{submission.sha}") is None
            assert await env_redis.get(f"ingest:by_sha:{submission.sha}") is None
            assert await queue.get_active(env_redis, "acme") == 0
            pending = await env_redis.xpending(queue.QUEUE_STREAM, "ingestors")
            assert pending["pending"] == 0
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_a_failure_naming_a_local_path_names_only_the_file(
        self, env_redis, redis_container
    ):
        """The failed event a client reads names the file the pipeline could
        not read, never where the worker keeps it."""
        worker_task, stop = await _spawn_worker(
            redis_container, _local_path_failure_processor
        )
        try:
            submission = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url=f"s3://bucket/acme:main/{LOCAL_NAME}",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme:main",
                wait=True,
                wait_timeout=10,
            )

            assert submission.final_event == {
                "state": "failed",
                "ingest_id": submission.ingest_id,
                "error": (
                    "Required transcription failed: [Errno 1094995529] Invalid "
                    f"data found when processing input: '{LOCAL_NAME}' (Context: "
                    f"content_path={LOCAL_NAME}, stage=transcription, "
                    "profile=video_embeddinggemma2_sv_chunk_30s) "
                    f"[{submission.ingest_id}_seg_0: CalledProcessError: "
                    f"ffmpeg could not open {LOCAL_NAME}]"
                ),
                "error_type": "IngestPipelineError",
            }
            stored = await queue.read_status_since(env_redis, submission.ingest_id)
            assert "/tmp/" not in json.dumps([event for _, event in stored])
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_the_uploaded_name_rides_on_the_first_status_event(
        self, client, env_redis
    ):
        """A client following an ingest by its id reads the name the content
        was uploaded under, not the content-addressed object key."""
        submission = await enqueue_ingestion(
            env_redis,
            task_events=TaskEventStore(env_redis),
            source_url=f"s3://bucket/acme:main/{LOCAL_NAME}",
            filename=UPLOAD_NAME,
            profile="video_embeddinggemma2_sv_chunk_30s",
            tenant_id="acme:main",
        )

        response = await client.get(f"/ingestion/{submission.ingest_id}/status")

        assert response.status_code == 200
        assert response.json()["history"] == [
            {
                "state": "queued",
                "ingest_id": submission.ingest_id,
                "source_url": f"s3://bucket/acme:main/{LOCAL_NAME}",
                "filename": UPLOAD_NAME,
                "profile": "video_embeddinggemma2_sv_chunk_30s",
                "tenant_id": "acme:main",
            }
        ]

    @pytest.mark.asyncio
    async def test_wait_returns_terminal_event_synchronously(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(redis_container, _stub_processor)
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/sync.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
                wait=True,
                wait_timeout=10,
            )
            assert result.state == "complete"
            assert result.final_event is not None
            assert result.final_event["state"] == "complete"
            assert result.final_event["result"]["keyframes"] == 2
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)


class TestBackpressure:
    @pytest.mark.asyncio
    async def test_per_tenant_concurrency_raises(self, env_redis, monkeypatch):
        """No worker running — submissions accumulate against the
        per-tenant counter. The 6th submission to ``acme`` (limit=5)
        must raise BackpressureError."""
        monkeypatch.setenv("INGEST_PER_TENANT_CONCURRENCY", "5")

        for i in range(5):
            await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url=f"s3://bucket/{i}.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )

        with pytest.raises(BackpressureError) as exc:
            await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/over.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
        assert exc.value.rejection.axis == "tenant"
        assert exc.value.rejection.current == 5
        assert exc.value.rejection.limit == 5

        # Other tenant unaffected
        other = await enqueue_ingestion(
            env_redis,
            task_events=TaskEventStore(env_redis),
            source_url="s3://bucket/other.mp4",
            filename=UPLOAD_NAME,
            profile="video_embeddinggemma2_sv_chunk_30s",
            tenant_id="other",
        )
        assert other.state == "queued"

    @pytest.mark.asyncio
    async def test_cluster_queue_depth_raises(self, env_redis, monkeypatch):
        monkeypatch.setenv("INGEST_QUEUE_DEPTH_LIMIT", "3")
        for i in range(3):
            await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url=f"s3://bucket/{i}.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id=f"t{i}",
            )

        with pytest.raises(BackpressureError) as exc:
            await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/over.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="t4",
            )
        assert exc.value.rejection.axis == "cluster"


class TestSseEndpoints:
    """The SSE + snapshot endpoints mounted at /ingestion/{id}/..."""

    @pytest.mark.asyncio
    async def test_sse_replays_history_then_streams_to_terminal(
        self, client, env_redis
    ):
        ingest_id = f"ing_{uuid.uuid4().hex[:8]}"
        await queue.publish_status(
            env_redis, ingest_id, {"state": "queued"}, tenant_id="acme:acme"
        )
        await queue.publish_status(
            env_redis, ingest_id, {"state": "running"}, tenant_id="acme:acme"
        )

        async def emit_complete():
            await asyncio.sleep(0.2)
            await queue.publish_status(
                env_redis,
                ingest_id,
                {"state": "complete", "result": {"ok": True}},
                tenant_id="acme:acme",
            )

        emitter = asyncio.create_task(emit_complete())

        async with client.stream(
            "GET",
            f"/ingestion/{ingest_id}/events?timeout_seconds=30",
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            seen_states: list[str] = []
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    payload = json.loads(line[len("data: ") :])
                    seen_states.append(payload.get("state"))
                    if payload.get("state") == "complete":
                        break

        await emitter
        assert seen_states == ["queued", "running", "complete"]

    @pytest.mark.asyncio
    async def test_sse_ends_by_itself_at_a_cancelled_job(self, client, env_redis):
        """``cancelled`` is terminal: the server closes the stream there."""
        ingest_id = f"ing_{uuid.uuid4().hex[:8]}"
        await queue.publish_status(
            env_redis, ingest_id, {"state": "queued"}, tenant_id="acme:acme"
        )
        await queue.publish_status(
            env_redis,
            ingest_id,
            {"state": "cancelled", "reason": "operator stop"},
            tenant_id="acme:acme",
        )

        started = time.monotonic()
        async with client.stream(
            "GET", f"/ingestion/{ingest_id}/events?timeout_seconds=30"
        ) as resp:
            payloads = [
                json.loads(line[len("data: ") :])
                async for line in resp.aiter_lines()
                if line.startswith("data: ")
            ]
        elapsed = time.monotonic() - started

        # Closed at the terminal event, not by the 30 s idle timeout.
        assert elapsed < 5.0, elapsed
        assert payloads == [
            {"state": "queued"},
            {"state": "cancelled", "reason": "operator stop"},
        ]

    @pytest.mark.asyncio
    async def test_status_endpoint_returns_history_snapshot(self, client, env_redis):
        ingest_id = f"ing_{uuid.uuid4().hex[:8]}"
        await queue.publish_status(
            env_redis, ingest_id, {"state": "queued"}, tenant_id="acme:acme"
        )
        await queue.publish_status(
            env_redis,
            ingest_id,
            {"state": "complete", "result": {"x": 1}},
            tenant_id="acme:acme",
        )

        r = await client.get(f"/ingestion/{ingest_id}/status")
        assert r.status_code == 200
        body = r.json()
        assert body["state"] == "complete"
        assert body["events_count"] == 2
        assert body["latest"]["result"]["x"] == 1
        assert [e["state"] for e in body["history"]] == ["queued", "complete"]

    @pytest.mark.asyncio
    async def test_status_endpoint_404_for_unknown_ingest(self, client):
        r = await client.get(f"/ingestion/never_existed_{os.getpid()}/status")
        assert r.status_code == 404


@pytest.mark.asyncio
async def test_events_rejects_malformed_last_event_id(client):
    """A malformed resume id used to make XREAD raise INSIDE the already-200
    SSE generator, killing the stream mid-flight; it must fail the request
    cleanly before the stream starts."""
    resp = await client.get("/ingestion/ing-x/events", params={"last-event-id": "abc"})
    assert resp.status_code == 400
    assert "stream id" in resp.json()["detail"]


class TestStatusApiRedisOutage:
    """Redis down is a dependency outage: the status routes answer 503 with a
    descriptive detail — never an opaque 500, and never a 200 SSE stream that
    dies mid-flight."""

    def _app(self):
        app = FastAPI()
        app.include_router(ingest_status.router, prefix="/ingestion")
        return app

    @pytest.mark.asyncio
    async def test_status_route_maps_redis_outage_to_503(self, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:29071/0")
        # A fresh client per URL: drop any cached healthy client.
        from cogniverse_core import redis_client

        await redis_client.close_redis()

        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://t"
        ) as client:
            response = await client.get("/ingestion/job-1/status")
        assert response.status_code == 503
        assert response.json() == {
            "detail": {
                "error": "ingest_status_store_unavailable",
                "message": "The ingestion status store did not answer; retry.",
                "failure": "ConnectionError",
                "ingest_id": "job-1",
            }
        }
        assert "29071" not in response.text

    @pytest.mark.asyncio
    async def test_events_route_maps_redis_outage_to_503(self, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:29071/0")
        from cogniverse_core import redis_client

        await redis_client.close_redis()

        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://t"
        ) as client:
            response = await client.get("/ingestion/job-1/events")
        assert response.status_code == 503
        assert response.json() == {
            "detail": {
                "error": "ingest_status_store_unavailable",
                "message": "The ingestion status store did not answer; retry.",
                "failure": "ConnectionError",
                "ingest_id": "job-1",
            }
        }
        assert "29071" not in response.text


async def _graph_incomplete_processor(job: IngestJob) -> dict:
    from cogniverse_runtime.ingestion_worker.worker import GraphStageIncomplete

    await asyncio.sleep(0.05)
    raise GraphStageIncomplete(
        f"graph extraction left 46 failed writes for ingest {job.ingest_id}"
    )


class TestWaitTimeoutRendering:
    """``wait=true`` that lapses before a terminal event must report the state
    the stream last showed, flagged as a lapsed wait — never a synthetic
    ``queued`` that reads as "nobody has picked this up yet" while the worker
    is retrying or running it."""

    @pytest.mark.asyncio
    async def test_lapsed_wait_reports_the_retrying_state_and_its_error(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(
            redis_container, _graph_incomplete_processor
        )
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/graph-stalls.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
                wait=True,
                # The wait always lapses here: retrying is not terminal, so no
                # budget ends it early. 10s clears the 0.7s enqueue-to-retrying
                # path measured on this host with margin for a loaded one.
                wait_timeout=10,
            )
            assert result.wait_timed_out is True
            assert result.final_event is None
            assert result.state == "retrying"
            assert result.last_event == {
                "state": "retrying",
                "ingest_id": result.ingest_id,
                "error": (
                    "graph extraction left 46 failed writes for ingest "
                    f"{result.ingest_id}"
                ),
                "error_type": "GraphStageIncomplete",
            }
            states = [
                event["state"]
                for _, event in await queue.read_status_since(
                    env_redis, result.ingest_id
                )
            ]
            assert states == ["queued", "running", "retrying"]
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_lapsed_wait_on_a_running_job_reports_running(
        self, env_redis, redis_container, monkeypatch
    ):
        monkeypatch.setenv("INGEST_CONSUMER_ID", "worker-under-test")
        release = asyncio.Event()

        async def stalled_processor(job: IngestJob) -> dict:
            await release.wait()
            return await _stub_processor(job)

        worker_task, stop = await _spawn_worker(redis_container, stalled_processor)
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/slow.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
                wait=True,
                wait_timeout=2,
            )
            assert (result.wait_timed_out, result.final_event, result.state) == (
                True,
                None,
                "running",
            )
            assert result.last_event == {
                "state": "running",
                "ingest_id": result.ingest_id,
                "consumer_id": "worker-under-test",
            }
        finally:
            release.set()
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_terminal_within_the_wait_is_not_flagged(
        self, env_redis, redis_container
    ):
        worker_task, stop = await _spawn_worker(redis_container, _stub_processor)
        try:
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/fast.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
                wait=True,
                wait_timeout=10,
            )
            assert (result.wait_timed_out, result.state) == (False, "complete")
            assert result.last_event == result.final_event
            assert result.final_event["result"]["keyframes"] == 2
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)

    @pytest.mark.asyncio
    async def test_a_cancelled_job_ends_the_wait(self, env_redis):
        from cogniverse_runtime.ingestion_worker.submit_api import _wait_for_terminal

        ingest_id = f"ingest_{uuid.uuid4().hex}"
        cancelled = {"state": "cancelled", "ingest_id": ingest_id, "reason": "stop"}
        await queue.publish_status(
            env_redis, ingest_id, {"state": "queued"}, tenant_id="acme:acme"
        )
        await queue.publish_status(
            env_redis, ingest_id, cancelled, tenant_id="acme:acme"
        )

        outcome = await _wait_for_terminal(env_redis, ingest_id, 30)

        assert (outcome.terminal, outcome.last_event) == (cancelled, cancelled)
        assert outcome.timed_out is False

    @pytest.mark.asyncio
    async def test_wait_on_a_missing_status_stream_raises(self, env_redis):
        from cogniverse_runtime.ingestion_worker.submit_api import (
            StatusStreamUnavailable,
            _wait_for_terminal,
        )

        ingest_id = f"ingest_{uuid.uuid4().hex}"
        with pytest.raises(
            StatusStreamUnavailable,
            match=(
                f"No status events for ingest {ingest_id} within 1s: the status "
                "stream is missing or expired, so its state cannot be reported"
            ),
        ):
            await _wait_for_terminal(env_redis, ingest_id, 1)


async def _fed_processor(job: IngestJob) -> dict:
    await asyncio.sleep(0.05)
    return {
        "video_id": job.ingest_id,
        "results": {
            "keyframes": {"keyframes": [{"id": 0}, {"id": 1}, {"id": 2}]},
            "embeddings": {"documents_fed": 7},
        },
    }


async def _read_sse(client, ingest_id: str) -> tuple[int, list[str], float, dict]:
    """GET the events route; the status code, every non-blank line, the
    seconds it took to end, and the JSON body of a non-200 answer. A route
    that streams keep-alives instead of ending fails the wait."""
    started = time.monotonic()
    response = await asyncio.wait_for(
        client.get(f"/ingestion/{ingest_id}/events?timeout_seconds=30"), timeout=10
    )
    elapsed = time.monotonic() - started
    lines = [line for line in response.text.split("\n") if line]
    body = response.json() if response.status_code != 200 else {}
    return response.status_code, lines, elapsed, body


class TestTerminalRecordOutlivesStatusStream:
    """An ingest's outcome stays readable for as long as its done marker
    dedupes resubmits, not only for the status stream's TTL."""

    PROFILE = "video_embeddinggemma2_sv_chunk_30s"

    async def _run_then_expire_stream(
        self, env_redis, redis_container, processor, source_url, terminal_state
    ):
        worker_task, stop = await _spawn_worker(redis_container, processor)
        try:
            submission = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url=source_url,
                filename=UPLOAD_NAME,
                profile=self.PROFILE,
                tenant_id="acme",
            )
            await _wait_for_state(env_redis, submission.ingest_id, terminal_state)
        finally:
            stop.set()
            await asyncio.wait_for(worker_task, timeout=30)
        stored = await queue.read_status_since(env_redis, submission.ingest_id)
        terminal = stored[-1][1]
        stream_key = f"{queue.STATUS_STREAM_KEY_PREFIX}{submission.ingest_id}"
        assert await env_redis.delete(stream_key) == 1
        return submission, terminal

    @pytest.mark.asyncio
    async def test_completed_ingest_reads_its_outcome_after_the_stream_expired(
        self, client, env_redis, redis_container
    ):
        submission, terminal = await self._run_then_expire_stream(
            env_redis,
            redis_container,
            _fed_processor,
            "s3://bucket/outlives.mp4",
            "complete",
        )
        ingest_id = submission.ingest_id
        assert terminal == {
            "state": "complete",
            "ingest_id": ingest_id,
            "result": {
                "video_id": ingest_id,
                "keyframes": 3,
                "documents_fed": 7,
                "chunks": 7,
            },
        }

        status = await client.get(f"/ingestion/{ingest_id}/status")
        assert status.status_code == 200
        assert status.json() == {
            "ingest_id": ingest_id,
            "state": "complete",
            "events_count": 1,
            "latest": terminal,
            "history": [terminal],
        }

        code, lines, elapsed, _ = await _read_sse(client, ingest_id)
        assert (code, lines) == (200, [f"data: {json.dumps(terminal)}"])
        assert elapsed < 2.0, elapsed

        record_pttl = await env_redis.pttl(
            f"{queue.TERMINAL_RECORD_KEY_PREFIX}{ingest_id}"
        )
        done_pttl = await env_redis.pttl(f"ingest:done:{submission.sha}")
        assert 58_000 <= done_pttl <= 60_000, done_pttl
        assert abs(record_pttl - done_pttl) <= 2_000, (record_pttl, done_pttl)

        resubmit = await enqueue_ingestion(
            env_redis,
            task_events=TaskEventStore(env_redis),
            source_url="s3://bucket/outlives.mp4",
            filename="Renamed Kangaroo.mp4",
            profile=self.PROFILE,
            tenant_id="acme",
        )
        assert (resubmit.ingest_id, resubmit.existing, resubmit.state) == (
            ingest_id,
            True,
            "complete",
        )
        snapshot = {
            **terminal,
            "existing": True,
            "source_url": "s3://bucket/outlives.mp4",
            "filename": "Renamed Kangaroo.mp4",
            "profile": self.PROFILE,
            "tenant_id": "acme",
        }
        status = await client.get(f"/ingestion/{ingest_id}/status")
        assert status.json() == {
            "ingest_id": ingest_id,
            "state": "complete",
            "events_count": 1,
            "latest": snapshot,
            "history": [snapshot],
        }
        assert status.json()["latest"]["result"] == terminal["result"]
        assert await queue.queue_depth(env_redis) == 0

    @pytest.mark.asyncio
    async def test_failed_ingest_keeps_its_error_after_the_stream_expired(
        self, client, env_redis, redis_container
    ):
        submission, terminal = await self._run_then_expire_stream(
            env_redis,
            redis_container,
            _failing_processor,
            "s3://bucket/outlives-failed.mp4",
            "failed",
        )
        ingest_id = submission.ingest_id
        assert terminal == {
            "state": "failed",
            "ingest_id": ingest_id,
            "error": f"intentional failure for {ingest_id}",
            "error_type": "RuntimeError",
        }

        status = await client.get(f"/ingestion/{ingest_id}/status")
        assert status.status_code == 200
        assert status.json() == {
            "ingest_id": ingest_id,
            "state": "failed",
            "events_count": 1,
            "latest": terminal,
            "history": [terminal],
        }
        code, lines, elapsed, _ = await _read_sse(client, ingest_id)
        assert (code, lines) == (200, [f"data: {json.dumps(terminal)}"])
        assert elapsed < 2.0, elapsed

        record_pttl = await env_redis.pttl(
            f"{queue.TERMINAL_RECORD_KEY_PREFIX}{ingest_id}"
        )
        assert 58_000 <= record_pttl <= 60_000, record_pttl
        assert await env_redis.get(f"ingest:done:{submission.sha}") is None

    @pytest.mark.asyncio
    async def test_events_for_an_unknown_ingest_answer_404_at_once(self, client):
        ingest_id = f"never_existed_{uuid.uuid4().hex[:8]}"
        detail = {"detail": f"No status events for ingest_id={ingest_id!r}"}

        code, _, elapsed, body = await _read_sse(client, ingest_id)
        status = await client.get(f"/ingestion/{ingest_id}/status")

        assert (code, body) == (404, detail)
        assert elapsed < 2.0, elapsed
        assert (status.status_code, status.json()) == (404, detail)

    @pytest.mark.asyncio
    async def test_concurrent_resubmits_after_expiry_read_one_identical_record(
        self, client, env_redis, redis_container
    ):
        submission, terminal = await self._run_then_expire_stream(
            env_redis,
            redis_container,
            _fed_processor,
            "s3://bucket/outlives-race.mp4",
            "complete",
        )
        ingest_id = submission.ingest_id
        racers = 8
        rendezvous = asyncio.Barrier(racers)

        async def _resubmit_then_read():
            await rendezvous.wait()
            result = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/outlives-race.mp4",
                filename=UPLOAD_NAME,
                profile=self.PROFILE,
                tenant_id="acme",
            )
            status = await client.get(f"/ingestion/{result.ingest_id}/status")
            return result, status.status_code, status.json()

        outcomes = await asyncio.gather(*(_resubmit_then_read() for _ in range(racers)))

        snapshot = {
            **terminal,
            "existing": True,
            "source_url": "s3://bucket/outlives-race.mp4",
            "filename": UPLOAD_NAME,
            "profile": self.PROFILE,
            "tenant_id": "acme",
        }
        expected_status = {
            "ingest_id": ingest_id,
            "state": "complete",
            "events_count": 1,
            "latest": snapshot,
            "history": [snapshot],
        }
        assert [(r.ingest_id, r.existing, r.state) for r, _, _ in outcomes] == [
            (ingest_id, True, "complete")
        ] * racers
        assert [(code, body) for _, code, body in outcomes] == [
            (200, expected_status)
        ] * racers
        assert [
            event for _, event in await queue.read_status_since(env_redis, ingest_id)
        ] == [snapshot]
        assert await queue.queue_depth(env_redis) == 0


def _restricted_redis_url(redis_url: str, user: str) -> str:
    return redis_url.replace("redis://", f"redis://{user}@", 1)


async def _create_acl_user(admin, user: str, key_patterns: list[str]) -> None:
    await admin.execute_command(
        "ACL", "SETUSER", user, "reset", "on", "nopass", "+@all", "&*", *key_patterns
    )


class TestTerminalRecordFaults:
    """A Redis that refuses the terminal record surfaces the refusal: the
    worker's terminal write raises naming the ingest, writes neither the
    record nor the terminal event and leaves the job for the reaper to
    settle, and the status routes answer 503 rather than reading a refused
    record as no record."""

    @pytest.mark.asyncio
    async def test_a_refused_terminal_record_leaves_the_job_for_the_reaper(
        self, env_redis, redis_container
    ):
        import redis.asyncio as aioredis
        from redis.exceptions import NoPermissionError

        from cogniverse_runtime.ingestion_worker import idempotency, reaper, worker

        user = "worker_without_terminal_records"
        await _create_acl_user(
            env_redis,
            user,
            [
                f"~{queue.QUEUE_STREAM}",
                f"~{queue.STATUS_STREAM_KEY_PREFIX}*",
                f"~{queue.ACTIVE_KEY_PREFIX}*",
                f"~{queue.TENANT_DELETED_KEY_PREFIX}*",
                f"~{queue.TENANT_INGESTS_KEY_PREFIX}*",
                f"~{queue.SETTLEMENT_KEY_PREFIX}*",
                f"~{idempotency.DONE_KEY_PREFIX}*",
                f"~{idempotency.INFLIGHT_KEY_PREFIX}*",
                f"~{idempotency.SUBMITTED_KEY_PREFIX}*",
                f"~{worker.GRAPH_PENDING_KEY_PREFIX}*",
                f"~{worker.GRAPH_REDRIVE_KEY_PREFIX}*",
            ],
        )
        restricted = aioredis.from_url(
            _restricted_redis_url(redis_container, user), decode_responses=True
        )
        try:
            config = WorkerConfig()
            submission = await enqueue_ingestion(
                env_redis,
                task_events=TaskEventStore(env_redis),
                source_url="s3://bucket/refused-record.mp4",
                filename=UPLOAD_NAME,
                profile="video_embeddinggemma2_sv_chunk_30s",
                tenant_id="acme",
            )
            [job] = await queue.claim(
                restricted,
                config.consumer_group,
                config.consumer_id,
                block_ms=1000,
                terminal_ttl_seconds=config.idempotency_ttl,
            )

            with pytest.raises(queue.TerminalStatusUnpublished) as caught:
                await worker._process_job(
                    restricted, job, config, processor=_fed_processor
                )
        finally:
            await restricted.aclose()
            await env_redis.execute_command("ACL", "DELUSER", user)

        ingest_id = submission.ingest_id
        assert str(caught.value) == (
            f"terminal status 'complete' for ingest {ingest_id} was not stored"
        )
        assert type(caught.value.__cause__) is NoPermissionError
        record_key = f"{queue.TERMINAL_RECORD_KEY_PREFIX}{ingest_id}"
        assert await env_redis.exists(record_key) == 0
        assert [
            event["state"]
            for _, event in await queue.read_status_since(env_redis, ingest_id)
        ] == ["queued", "running"]
        terminal = {
            "state": "complete",
            "ingest_id": ingest_id,
            "result": {
                "video_id": ingest_id,
                "keyframes": 3,
                "documents_fed": 7,
                "chunks": 7,
            },
        }
        # Refused, the job is finished but unsettled: its slot is held, its
        # entry pending, its terminal event stored for whoever settles it.
        assert await queue.read_settlement(env_redis, job.message_id) == terminal
        assert await queue.get_active(env_redis, "acme") == 1
        pending = await env_redis.xpending(queue.QUEUE_STREAM, config.consumer_group)
        assert pending["pending"] == 1
        assert await env_redis.get(f"ingest:done:{submission.sha}") == ingest_id

        reran: list = []

        async def _must_not_rerun(job):
            reran.append(job.ingest_id)
            return {}

        recovered = await reaper.run_reaper_once(
            env_redis, config, min_idle_ms=0, processor=_must_not_rerun
        )

        assert (recovered, reran) == (1, [])
        assert [
            event for _, event in await queue.read_status_since(env_redis, ingest_id)
        ][1:] == [
            {
                "state": "running",
                "ingest_id": ingest_id,
                "consumer_id": config.consumer_id,
            },
            terminal,
        ]
        assert await queue.read_terminal_record(env_redis, ingest_id) == terminal
        assert await queue.read_settlement(env_redis, job.message_id) is None
        assert await queue.get_active(env_redis, "acme") == 0
        pending = await env_redis.xpending(queue.QUEUE_STREAM, config.consumer_group)
        assert pending["pending"] == 0
        assert await queue.queue_depth(env_redis) == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["status", "events"])
    async def test_a_refused_record_read_answers_503(
        self, client, env_redis, redis_container, monkeypatch, route
    ):
        ingest_id = f"ingest_{uuid.uuid4().hex}"
        await queue.publish_terminal_status(
            env_redis,
            ingest_id,
            {"state": "complete", "ingest_id": ingest_id, "result": {"chunks": 1}},
            tenant_id="acme:acme",
            record_ttl_seconds=60,
        )
        stream_key = f"{queue.STATUS_STREAM_KEY_PREFIX}{ingest_id}"
        assert await env_redis.delete(stream_key) == 1
        user = "status_reader_without_terminal_records"
        await _create_acl_user(env_redis, user, [f"~{queue.STATUS_STREAM_KEY_PREFIX}*"])
        await close_redis()
        monkeypatch.setenv("REDIS_URL", _restricted_redis_url(redis_container, user))
        try:
            response = await asyncio.wait_for(
                client.get(f"/ingestion/{ingest_id}/{route}"), timeout=10
            )
        finally:
            await close_redis()
            admin = await get_redis(redis_container)
            await admin.execute_command("ACL", "DELUSER", user)

        assert response.status_code == 503
        assert response.json() == {
            "detail": {
                "error": "ingest_status_store_unavailable",
                "message": "The ingestion status store did not answer; retry.",
                "failure": "NoPermissionError",
                "ingest_id": ingest_id,
            }
        }
