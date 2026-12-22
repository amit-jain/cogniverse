"""Required transcription settles the real pipeline and Redis job together."""

import asyncio
import json
import logging
import os
import re
import socket
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import pytest_asyncio
import requests
from redis.asyncio import Redis
from redis.exceptions import ConnectionError

from cogniverse_core.common.models.whisper_transcription import (
    FALLBACK_TEMPERATURES,
    TRANSCRIBE_ATTEMPTS,
    compression_ratio,
    pcm16_wav_samples,
    split_for_whisper,
)
from cogniverse_core.ingestion.exceptions import ContentProcessingError
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.ingestion.pipeline import PipelineConfig, VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors import served_model
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor
from cogniverse_runtime.ingestion_worker import idempotency, queue, reaper
from cogniverse_runtime.ingestion_worker.submit_api import (
    EnqueueResult,
    enqueue_ingestion,
)
from cogniverse_runtime.ingestion_worker.worker import WorkerConfig, _process_job
from cogniverse_runtime.task_events import INGESTION, TaskEventStore, stream_event
from tests.utils.voice_detection_http import ScriptedVoiceDetector

pytestmark = pytest.mark.integration


@pytest.fixture
def detector():
    """A voice detector hearing clear speech in every chunk until a test sets
    ``heard`` or ``fail_status``."""
    with ScriptedVoiceDetector() as running:
        yield running


@pytest_asyncio.fixture
async def job_redis(monkeypatch):
    name = f"ingestion-transcription-{os.getpid()}"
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
            except ConnectionError:
                pass
            await asyncio.sleep(0.05)
        else:
            pytest.fail("test Redis did not become ready")
        yield client
    finally:
        if client:
            await client.aclose()
        subprocess.run(["docker", "rm", "-f", name], check=True, capture_output=True)


@pytest.fixture
def failing_asr():
    entered = threading.Event()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"openai/whisper-tiny"}]}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            entered.set()
            release.wait(10)
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"detail":"transcription service unavailable"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", entered, release
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


def _asr_handler(recovered: threading.Event):
    """Answers 503, as an ASR server stopping for a teacher run does, until
    ``recovered`` is set, and then transcribes every chunk as "hello there"."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"openai/whisper-tiny"}]}')

        def do_POST(self):
            sent = self.rfile.read(int(self.headers["Content-Length"]))
            if not recovered.is_set():
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"detail":"transcription service unavailable"}')
                return
            audio = sent[sent.index(b"RIFF") : sent.rindex(b"\r\n--")]
            seconds = len(pcm16_wav_samples(audio)) / 16000
            answer = {"text": " hello there"}
            if b'name="response_format"\r\n\r\nverbose_json\r\n' in sent:
                answer.update(
                    language="en",
                    duration=str(seconds),
                    segments=[{"start": 0.0, "end": 1.0, "text": " hello there"}],
                )
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


@contextmanager
def _asr_server(recovered: threading.Event, port: int = 0):
    server = ThreadingHTTPServer(("127.0.0.1", port), _asr_handler(recovered))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def recovering_asr():
    recovered = threading.Event()
    with _asr_server(recovered) as url:
        yield url, recovered


# A decode loop takes a different shape each time it is sampled: one loop per
# fallback temperature, no two on the same phrase.
LOOPS = {
    temperature: f" {phrase}" * 60
    for temperature, phrase in zip(
        FALLBACK_TEMPERATURES,
        ("I'm gonna do it!", "Do it!", "Gonna!", "Watch me!", "Here I go!", "Now!"),
        strict=True,
    )
}
_TEMPERATURE = re.compile(rb'name="temperature"\r\n\r\n([^\r]*)\r\n')
UPLOAD_NAME = "gonna-do-it.mp4"


@pytest.fixture(params=[None, LOOPS], ids=["empty", "loop"])
def unusable_asr(request):
    """Answers every transcription the way the cluster's ROCm Whisper answers
    some: HTTP 200 with an empty transcript, or a repetition loop, and no
    segments. Each answer waits for ``answering``, set unless a test clears
    it."""
    loops = request.param
    posts: list[int] = []
    answering = threading.Event()
    answering.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"openai/whisper-tiny"}]}')

        def do_POST(self):
            sent = self.rfile.read(int(self.headers["Content-Length"]))
            posts.append(len(posts))
            answering.wait(30)
            temperature = float(_TEMPERATURE.search(sent).group(1))
            text = loops[temperature] if loops else ""
            body = json.dumps(
                {"text": text, "language": "en", "duration": 1.0, "segments": []}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", posts, loops, answering
    finally:
        answering.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def improbable_asr():
    """Answers every transcription with one phrase whose timed answer has a
    mean log-probability of -1.4, as Whisper answers a chunk with no speech."""
    posts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"openai/whisper-tiny"}]}')

        def do_POST(self):
            sent = self.rfile.read(int(self.headers["Content-Length"]))
            timed = b"verbose_json" in sent
            posts.append("verbose_json" if timed else "json")
            answer: dict = {"text": " Thank you."}
            if timed:
                answer.update(
                    language="en",
                    duration=1.0,
                    segments=[
                        {
                            "start": 0.0,
                            "end": 1.0,
                            "text": " Thank you.",
                            "avg_logprob": -1.4,
                        }
                    ],
                )
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", posts
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def second_chunk_looping_asr():
    """Answers every chunk "hello there", timed short of its end, except that
    the json answers for the chunk after the first 30 s loop at every
    temperature."""
    asked: list[tuple[float, str, float]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"openai/whisper-tiny"}]}')

        def do_POST(self):
            sent = self.rfile.read(int(self.headers["Content-Length"]))
            temperature = float(_TEMPERATURE.search(sent).group(1))
            timed = b'name="response_format"\r\n\r\nverbose_json\r\n' in sent
            audio = sent[sent.index(b"RIFF") : sent.rindex(b"\r\n--")]
            seconds = len(pcm16_wav_samples(audio)) / 16000
            first = seconds > 20
            asked.append(
                (round(seconds, 2), "verbose_json" if timed else "json", temperature)
            )
            if timed:
                answer = {
                    "text": " hello there",
                    "language": "en",
                    "duration": str(seconds),
                    "segments": [{"start": 0.0, "end": 1.0, "text": " hello there"}],
                }
            else:
                answer = {"text": " hello there" if first else LOOPS[temperature]}
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", asked
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def make_video(path: Path, *, audio: bool, seconds: int = 1):
    args = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=64x64:r=5:d={seconds}",
    ]
    if audio:
        args += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-c:a",
            "aac",
        ]
    subprocess.run(
        args + ["-c:v", "libx264", "-threads", "1", str(path)],
        check=True,
        capture_output=True,
    )


def transcription_pipeline(tmp_path, endpoint, voice_endpoint=None):
    pipeline = VideoIngestionPipeline(
        tenant_id="prodfixingestion:transcription",
        schema_name="transcription",
        config=PipelineConfig(generate_embeddings=False, generate_descriptions=False),
        app_config={
            "backend": {
                "profiles": {
                    "transcription": {
                        "strategies": {
                            "transcription": {
                                "class": "AudioTranscriptionStrategy",
                                "params": {},
                            },
                        }
                    }
                }
            }
        },
    )
    pipeline.profile_output_dir = tmp_path / "processing"
    pipeline.profile_output_dir.mkdir()
    pipeline.processor_manager._processors["audio"] = AudioProcessor(
        logging.getLogger(__name__), endpoint=endpoint, voice_endpoint=voice_endpoint
    )
    return pipeline


async def run_job(redis, pipeline, video):
    config = WorkerConfig()
    config.consumer_id = "transcription"
    config.job_deadline_s = 30
    submitted = await enqueue_ingestion(
        redis,
        task_events=TaskEventStore(redis),
        source_url=video.as_uri(),
        filename=UPLOAD_NAME,
        profile="transcription",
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
        return await pipeline.process_video_async_with_strategies(video)

    await _process_job(redis, jobs[0], config, processor=process)
    events = await redis.xrange(f"ingest:status:{submitted.ingest_id}")
    return submitted, [json.loads(fields["data"]) for _, fields in events]


@pytest.mark.asyncio
async def test_an_asr_outage_leaves_the_job_pending_until_the_reaper_completes_it(
    job_redis, recovering_asr, detector, tmp_path
):
    """A 5xx from ASR is an outage another attempt gets past: the job lands
    as ``retrying``, keeps its queue entry, tenant slot and in-flight marker
    (a resubmission joins it), and the reaper's re-drive completes it once
    ASR answers again."""
    endpoint, recovered = recovering_asr
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)

    submitted, events = await run_job(job_redis, pipeline, video)

    assert [event["state"] for event in events] == ["queued", "running", "retrying"]
    assert {k: events[-1][k] for k in ("error", "error_type")} == {
        "error": (
            "Required transcription failed: 503 Server Error: Service "
            f"Unavailable for url: {endpoint}/v1/audio/transcriptions "
            "(Context: content_path=spoken.mp4, stage=transcription, "
            "profile=transcription)"
        ),
        "error_type": "TransientIngestFailure",
    }
    config = WorkerConfig()
    pending = await job_redis.xpending(queue.QUEUE_STREAM, config.consumer_group)
    assert pending["pending"] == 1
    assert await queue.get_active(job_redis, pipeline.tenant_id) == 1
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None
    joined = await enqueue_ingestion(
        job_redis,
        task_events=TaskEventStore(job_redis),
        source_url=video.as_uri(),
        filename=UPLOAD_NAME,
        profile="transcription",
        tenant_id=pipeline.tenant_id,
    )
    assert (joined.existing, joined.ingest_id) == (True, submitted.ingest_id)

    recovered.set()
    config.consumer_id = "reaper"

    async def process(job):
        return await pipeline.process_video_async_with_strategies(video)

    assert (
        await reaper.run_reaper_once(
            job_redis, config, min_idle_ms=0, processor=process
        )
        == 1
    )

    states = [
        json.loads(fields["data"])["state"]
        for _, fields in await job_redis.xrange(f"ingest:status:{submitted.ingest_id}")
    ]
    assert states == ["queued", "running", "retrying", "running", "complete"]
    pending = await job_redis.xpending(queue.QUEUE_STREAM, config.consumer_group)
    assert pending["pending"] == 0
    assert await queue.get_active(job_redis, pipeline.tenant_id) == 0
    assert (
        await idempotency.get_done_ingest_id(job_redis, submitted.sha)
        == submitted.ingest_id
    )


@pytest.mark.asyncio
async def test_an_absent_asr_service_is_reported_retried_and_leaves_the_upload_repeatable(
    job_redis, detector, monkeypatch, tmp_path
):
    """ASR scaled to zero refuses connections, here to a worker that has not
    yet asked it for its model. The job lands as ``retrying``; a waited upload
    of the file is answered with that state and its reason; past the delivery
    cap the run is ``failed`` with nothing held; and the next upload is a new
    run, which completes once ASR is back."""
    monkeypatch.setattr(
        served_model,
        "get_inference_service_spec",
        lambda name: replace(
            get_inference_service_spec(name), boot_deadline_seconds=1.0
        ),
    )
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    config = WorkerConfig()
    config.consumer_id = "reaper"
    config.reaper_max_deliveries = 2

    async def process(job):
        return await pipeline.process_video_async_with_strategies(video)

    async def sweep():
        return await reaper.run_reaper_once(
            job_redis, config, min_idle_ms=0, processor=process
        )

    async def events_of(ingest_id):
        return [e for _, e in await queue.read_status_since(job_redis, ingest_id)]

    first, events = await run_job(job_redis, pipeline, video)

    assert [event["state"] for event in events] == ["queued", "running", "retrying"]
    assert events[-1]["error_type"] == "TransientIngestFailure"
    assert events[-1]["error"].startswith(
        f"Required transcription failed: Inference endpoint {endpoint}/v1 "
        "(vllm_asr) did not report a served model id within 1s over 2 attempts; "
        "last error: ConnectionError: "
    )

    waited = await enqueue_ingestion(
        job_redis,
        task_events=TaskEventStore(job_redis),
        source_url=video.as_uri(),
        filename=UPLOAD_NAME,
        profile="transcription",
        tenant_id=pipeline.tenant_id,
        wait=True,
        wait_timeout=1,
    )
    assert waited == EnqueueResult(
        ingest_id=first.ingest_id,
        sha=first.sha,
        state="retrying",
        existing=True,
        final_event=None,
        wait_timed_out=True,
        last_event=events[-1],
    )

    assert [await sweep(), await sweep(), await sweep()] == [1, 1, 0]
    events = await events_of(first.ingest_id)
    assert [event["state"] for event in events] == [
        "queued",
        "running",
        "retrying",
        "running",
        "retrying",
        "failed",
    ]
    assert events[-1] == {
        "state": "failed",
        "ingest_id": first.ingest_id,
        "error": (
            "abandoned after 3 deliveries without completing; last attempt: "
            f"{events[-2]['error_type']}: {events[-2]['error']}"
        ),
        "error_type": "MaxDeliveriesExceeded",
    }
    assert await queue.get_active(job_redis, pipeline.tenant_id) == 0
    assert await idempotency.get_done_ingest_id(job_redis, first.sha) is None

    recovered = threading.Event()
    recovered.set()
    with _asr_server(recovered, port):
        second, events = await run_job(job_redis, pipeline, video)

    assert (second.existing, second.sha) == (False, first.sha)
    assert second.ingest_id != first.ingest_id
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert (
        await idempotency.get_done_ingest_id(job_redis, second.sha) == second.ingest_id
    )


def test_transcription_failure_raises_and_writes_no_transcript(
    failing_asr, detector, tmp_path
):
    """A failing ASR call raises with the video and stage; no transcript file
    is written and no dict standing in for a transcript is returned."""
    endpoint, _, release = failing_asr
    release.set()
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    processor = AudioProcessor(
        logging.getLogger(__name__), endpoint=endpoint, voice_endpoint=detector.url
    )

    with pytest.raises(ContentProcessingError) as raised:
        processor.transcribe_audio(video, tmp_path / "out")

    assert raised.value.context == {
        "original_type": "HTTPError",
        "content_path": str(video),
        "stage": "transcription",
        "profile": None,
    }
    assert raised.value.args == (
        f"503 Server Error: Service Unavailable for url: "
        f"{endpoint}/v1/audio/transcriptions",
    )
    assert type(raised.value.__cause__) is requests.HTTPError
    assert raised.value.__cause__.response.status_code == 503
    assert list((tmp_path / "out" / "transcripts").iterdir()) == []


@pytest.mark.asyncio
async def test_concurrent_silent_video_succeeds_while_asr_request_fails(
    failing_asr, detector, tmp_path
):
    endpoint, entered, release = failing_asr
    spoken = tmp_path / "spoken.mp4"
    silent = tmp_path / "silent.mp4"
    make_video(spoken, audio=True)
    make_video(silent, audio=False)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    task = asyncio.create_task(pipeline.process_video_async_with_strategies(spoken))
    try:
        assert await asyncio.to_thread(entered.wait, 10) is True
        quiet = await pipeline.process_video_async_with_strategies(silent)
        assert quiet["status"] == "completed"
        transcript = quiet["results"]["transcript"]
        assert {k: transcript[k] for k in ("video_id", "full_text", "segments")} == {
            "video_id": "silent",
            "full_text": "",
            "segments": [],
        }
        assert "error" not in transcript
    finally:
        release.set()
        failed = await task
    assert failed["status"] == "failed"
    assert failed["error_context"]["stage"] == "transcription"
    assert failed["error_context"]["content_path"] == str(spoken)
    # A 503 is an outage another attempt can get past.
    assert failed["transient"] is True


@pytest.mark.asyncio
async def test_silent_video_completes_on_the_local_branch(tmp_path):
    silent = tmp_path / "silent.mp4"
    make_video(silent, audio=False)
    pipeline = transcription_pipeline(tmp_path, None)
    processor = pipeline.processor_manager._processors["audio"]
    assert processor.endpoint is None
    result = await pipeline.process_video_async_with_strategies(silent)
    assert result["status"] == "completed"
    transcript = result["results"]["transcript"]
    assert {k: transcript[k] for k in ("video_id", "full_text", "segments")} == {
        "video_id": "silent",
        "full_text": "",
        "segments": [],
    }
    assert "error" not in transcript
    # Nothing to transcribe is settled before either branch runs, so the
    # local model is never loaded for a container with no audio stream.
    assert processor._whisper is None


@pytest.mark.asyncio
async def test_local_transcription_failure_fails_the_job(job_redis, tmp_path):
    spoken = tmp_path / "spoken.mp4"
    make_video(spoken, audio=True)
    pipeline = transcription_pipeline(tmp_path, None)
    pipeline.processor_manager._processors["audio"] = AudioProcessor(
        logging.getLogger(__name__), model="whisper-nonexistent"
    )
    submitted, events = await run_job(job_redis, pipeline, spoken)
    assert [event["state"] for event in events] == ["queued", "running", "failed"]
    assert events[-1]["error_type"] == "IngestPipelineError"
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None


def unusable_failure(video: Path, loops: dict | None) -> str:
    """The pipeline's error for ``video`` when every answer is empty, or is
    its temperature's loop from ``loops``."""
    (chunk,) = split_for_whisper(
        pcm16_wav_samples(AudioProcessor._extract_audio_wav(video))
    )
    if loops:
        ratios = ", ".join(f"{compression_ratio(loop):.2f}" for loop in loops.values())
        reason = (
            f"(0.00-{chunk.end_s:.2f}s) came back unusable on all "
            f"{TRANSCRIBE_ATTEMPTS} attempts: {TRANSCRIBE_ATTEMPTS} repetition "
            f"loops (compression ratio {ratios}, above 2.4) and 0 empty"
        )
    else:
        reason = (
            f"(0.00-{chunk.end_s:.2f}s, loudest frame "
            f"{chunk.loudest_frame_dbfs:.1f} dBFS) carries sound but came back "
            f"with an empty transcript on all {TRANSCRIBE_ATTEMPTS} attempts"
        )
    return (
        f"Required transcription failed: {video}: chunk 0 {reason} (Context: "
        f"content_path={video}, stage=transcription, profile=transcription)"
    )


@pytest.mark.asyncio
async def test_an_unusable_answer_for_sound_fails_the_job_after_every_attempt(
    job_redis, unusable_asr, detector, tmp_path
):
    endpoint, posts, text, _ = unusable_asr
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)

    failed = await pipeline.process_video_async_with_strategies(video)

    assert failed["status"] == "failed"
    assert failed["error_context"]["stage"] == "transcription"
    assert failed["error"] == unusable_failure(video, text)
    # The server answered; asking again gets the same unusable answer.
    assert failed["transient"] is False
    assert len(posts) == 2 * TRANSCRIBE_ATTEMPTS

    submitted, events = await run_job(job_redis, pipeline, video)
    assert [event["state"] for event in events] == ["queued", "running", "failed"]
    assert events[-1]["error_type"] == "IngestPipelineError"
    assert len(posts) == 4 * TRANSCRIBE_ATTEMPTS
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None


def _error_events(task_id, read):
    """The error events among a task's events, as the event routes serve
    them."""
    events = [
        stream_event(INGESTION, task_id, read.tenant_id, entry_id, data)
        for _, entry_id, data in read.events
    ]
    return [
        {
            key: event[key]
            for key in ("event_type", "error_type", "error_message", "recoverable")
        }
        for event in events
        if event["event_type"] == "error"
    ]


@pytest.mark.asyncio
async def test_an_unusable_answer_reaches_the_task_events_as_an_error_event(
    job_redis, unusable_asr, detector, tmp_path, monkeypatch
):
    """Both ingestion paths report the chunk that came back unusable on every
    attempt through the job's task events: a queue-driven job ends with an
    error event carrying the worker's failure, and a /ingestion/start run
    reports the video's error event before its end."""
    from cogniverse_runtime.ingestion_worker import worker

    endpoint, _, text, _ = unusable_asr
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    store = TaskEventStore(job_redis)
    monkeypatch.setattr(worker, "_task_events", store)

    submitted, _ = await run_job(job_redis, pipeline, video)
    queued = await store.read(submitted.ingest_id, kind=INGESTION)

    started = await store.open_task(INGESTION, "start-job", pipeline.tenant_id)
    pipeline.event_queue = started
    batch = await pipeline.process_videos_concurrent([video])
    await started.finish_ingestion("complete", result={})
    run = await store.read("start-job", kind=INGESTION)

    failure = unusable_failure(video, text)
    assert queued.closed is True
    # The worker publishes a local path as its file name.
    assert _error_events(submitted.ingest_id, queued) == [
        {
            "event_type": "error",
            "error_type": "IngestPipelineError",
            "error_message": failure.replace(str(video), video.name),
            "recoverable": False,
        }
    ]
    assert (batch["successful"], batch["failed"]) == (0, 1)
    assert _error_events("start-job", run) == [
        {
            "event_type": "error",
            "error_type": "ContentProcessingError",
            "error_message": failure,
            "recoverable": True,
        }
    ]


@pytest.mark.asyncio
async def test_a_cancel_during_a_videos_retries_stops_before_the_next_video(
    job_redis, unusable_asr, detector, tmp_path
):
    """A cancellation recorded while the first video's first transcription
    request is unanswered lets that video finish its attempts, and the run
    stops before the second video asks the server anything."""
    endpoint, posts, text, answering = unusable_asr
    answering.clear()
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    make_video(first, audio=True)
    make_video(second, audio=True)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    store = TaskEventStore(job_redis, poll_interval_s=0.05)
    started = await store.open_task(INGESTION, "cancel-job", pipeline.tenant_id)
    pipeline.event_queue = started
    store.start()

    async def cancel_on_first_request():
        while not posts:
            await asyncio.sleep(0.01)
        try:
            return len(posts), await store.cancel(INGESTION, "cancel-job", "operator")
        finally:
            answering.set()

    try:
        canceller = asyncio.create_task(cancel_on_first_request())
        batch = await pipeline.process_videos_concurrent(
            [first, second], max_concurrent=1
        )
        requests_before_cancel, cancelled = await canceller
        await started.finish_ingestion(
            "cancelled", reason=started.cancellation_token.reason
        )
    finally:
        await store.close()
    run = await store.read("cancel-job", kind=INGESTION)
    last = stream_event(
        INGESTION, "cancel-job", run.tenant_id, run.events[-1][1], run.events[-1][2]
    )

    assert cancelled == "cancelled"
    assert requests_before_cancel == 1
    # The first video made every attempt; the second asked nothing.
    assert len(posts) == 2 * TRANSCRIBE_ATTEMPTS
    assert [(r["video_path"], r["status"]) for r in batch["results"]] == [
        (str(first), "failed"),
        (str(second), "cancelled"),
    ]
    assert batch["results"][0]["error"] == unusable_failure(first, text)
    assert (last["event_type"], last["state"], last["message"]) == (
        "status",
        "cancelled",
        "Ingestion cancelled: 0 completed, 1 cancelled",
    )
    assert _error_events("cancel-job", run) == [
        {
            "event_type": "error",
            "error_type": "ContentProcessingError",
            "error_message": unusable_failure(first, text),
            "recoverable": True,
        }
    ]


@pytest.mark.asyncio
async def test_a_looping_chunk_is_left_out_and_the_job_reports_it(
    job_redis, second_chunk_looping_asr, detector, tmp_path
):
    endpoint, asked = second_chunk_looping_asr
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True, seconds=45)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    chunks = split_for_whisper(
        pcm16_wav_samples(AudioProcessor._extract_audio_wav(video))
    )
    dropped = [
        {
            "chunk_index": 1,
            "start_s": chunks[1].start_s,
            "end_s": chunks[1].end_s,
            "heard": "speech",
            "reason": "garbled",
            "compression_ratios": [compression_ratio(loop) for loop in LOOPS.values()],
        }
    ]

    result = await pipeline.process_video_async_with_strategies(video)
    submitted, events = await run_job(job_redis, pipeline, video)

    assert len(chunks) == 2
    assert result["status"] == "completed"
    transcript = result["results"]["transcript"]
    assert (
        transcript["full_text"],
        transcript["segments"],
        transcript["dropped_chunks"],
    ) == ("hello there", [{"start": 0.0, "end": 1.0, "text": "hello there"}], dropped)
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert events[-1]["result"]["transcript_dropped_chunks"] == dropped
    assert [(fmt, t) for seconds, fmt, t in asked if seconds < 20] == 2 * (
        [("verbose_json", 0.0)] + [("json", t) for t in FALLBACK_TEMPERATURES]
    )
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) == (
        submitted.ingest_id
    )


def _only_chunk(video: Path):
    (chunk,) = split_for_whisper(
        pcm16_wav_samples(AudioProcessor._extract_audio_wav(video))
    )
    return chunk


@pytest.mark.asyncio
async def test_a_voice_detector_outage_leaves_the_job_pending_until_the_reaper_completes_it(
    job_redis, recovering_asr, detector, tmp_path
):
    """A detector answering 5xx is an outage another attempt gets past: the
    job lands as ``retrying`` naming the voice detection stage, speech-to-text
    is not asked, and the reaper's re-drive completes it once the detector
    answers again."""
    endpoint, recovered = recovering_asr
    recovered.set()
    detector.fail_status = 503
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    chunk = _only_chunk(video)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)

    submitted, events = await run_job(job_redis, pipeline, video)

    assert [event["state"] for event in events] == ["queued", "running", "retrying"]
    assert {k: events[-1][k] for k in ("error", "error_type")} == {
        "error": (
            "Required transcription failed: voice detection at "
            f"{detector.url}/detect/voice gave no answer for chunk 0 "
            f"(0.00-{chunk.end_s:.2f}s): HTTP 503: "
            '{"detail":"detector failing"} (Context: content_path=spoken.mp4, '
            "stage=voice_detection, profile=transcription)"
        ),
        "error_type": "TransientIngestFailure",
    }
    assert detector.requests == [(chunk.samples.tobytes(), None)]
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None

    detector.fail_status = None
    config = WorkerConfig()
    config.consumer_id = "reaper"

    async def process(job):
        return await pipeline.process_video_async_with_strategies(video)

    assert (
        await reaper.run_reaper_once(
            job_redis, config, min_idle_ms=0, processor=process
        )
        == 1
    )

    states = [
        json.loads(fields["data"])["state"]
        for _, fields in await job_redis.xrange(f"ingest:status:{submitted.ingest_id}")
    ]
    assert states == ["queued", "running", "retrying", "running", "complete"]
    assert (
        await idempotency.get_done_ingest_id(job_redis, submitted.sha)
        == submitted.ingest_id
    )


@pytest.mark.asyncio
async def test_a_voice_detector_answering_nonsense_fails_the_job(
    job_redis, recovering_asr, detector, tmp_path
):
    """An answer that is no level is the same on every attempt: the job
    fails at the voice detection stage and is not retried."""
    endpoint, recovered = recovering_asr
    recovered.set()
    detector.raw_answer = b'{"heard":"loud"}'
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    chunk = _only_chunk(video)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)

    failed = await pipeline.process_video_async_with_strategies(video)
    submitted, events = await run_job(job_redis, pipeline, video)

    assert (failed["status"], failed["transient"]) == ("failed", False)
    assert failed["error_context"]["stage"] == "voice_detection"
    assert failed["error"] == (
        "Required transcription failed: voice detection at "
        f"{detector.url}/detect/voice gave no answer for chunk 0 "
        f"(0.00-{chunk.end_s:.2f}s): heard is 'loud', not one of ['none', "
        f"'voice', 'speech'] (Context: content_path={video}, "
        "stage=voice_detection, profile=transcription)"
    )
    assert [event["state"] for event in events] == ["queued", "running", "failed"]
    assert events[-1]["error_type"] == "IngestPipelineError"
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) is None


@pytest.mark.asyncio
async def test_a_faint_voice_with_no_usable_answer_completes_the_job_and_reports_it(
    job_redis, unusable_asr, detector, tmp_path
):
    """The answers that fail a clear-speech job leave a faint-voice chunk out
    of the transcript: the job completes without text and its result lists
    the chunk with the reason."""
    endpoint, posts, loops, _ = unusable_asr
    detector.heard = lambda samples: "voice"
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    chunk = _only_chunk(video)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    dropped = [
        {
            "chunk_index": 0,
            "start_s": 0.0,
            "end_s": chunk.end_s,
            "heard": "voice",
            "reason": "garbled" if loops else "empty",
            "compression_ratios": (
                [compression_ratio(loop) for loop in loops.values()] if loops else []
            ),
        }
    ]

    result = await pipeline.process_video_async_with_strategies(video)
    submitted, events = await run_job(job_redis, pipeline, video)

    assert result["status"] == "completed"
    transcript = result["results"]["transcript"]
    assert (
        transcript["full_text"],
        transcript["segments"],
        transcript["voice_chunks"],
        transcript["dropped_chunks"],
    ) == (
        "",
        [],
        [{"chunk_index": 0, "start_s": 0.0, "end_s": chunk.end_s, "heard": "voice"}],
        dropped,
    )
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert events[-1]["result"]["transcript_dropped_chunks"] == dropped
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) == (
        submitted.ingest_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["voice", "speech"])
async def test_a_chunk_judged_not_speech_completes_the_job_and_reports_it(
    level, job_redis, improbable_asr, detector, tmp_path
):
    endpoint, posts = improbable_asr
    detector.heard = lambda samples: level
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    chunk = _only_chunk(video)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)
    dropped = [
        {
            "chunk_index": 0,
            "start_s": 0.0,
            "end_s": chunk.end_s,
            "heard": level,
            "reason": "not_speech",
            "compression_ratios": [],
        }
    ]

    result = await pipeline.process_video_async_with_strategies(video)
    submitted, events = await run_job(job_redis, pipeline, video)

    assert result["status"] == "completed"
    transcript = result["results"]["transcript"]
    assert (
        transcript["full_text"],
        transcript["language"],
        transcript["segments"],
        transcript["voice_chunks"],
        transcript["dropped_chunks"],
    ) == (
        "",
        "en",
        [],
        [{"chunk_index": 0, "start_s": 0.0, "end_s": chunk.end_s, "heard": level}],
        dropped,
    )
    assert posts == 2 * ["verbose_json", "json"]
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert events[-1]["result"]["transcript_dropped_chunks"] == dropped
    assert await idempotency.get_done_ingest_id(job_redis, submitted.sha) == (
        submitted.ingest_id
    )


@pytest.mark.asyncio
async def test_a_video_with_no_voice_completes_without_asking_speech_to_text(
    job_redis, unusable_asr, detector, tmp_path
):
    endpoint, posts, _, _ = unusable_asr
    detector.heard = lambda samples: "none"
    video = tmp_path / "spoken.mp4"
    make_video(video, audio=True)
    chunk = _only_chunk(video)
    pipeline = transcription_pipeline(tmp_path, endpoint, detector.url)

    result = await pipeline.process_video_async_with_strategies(video)
    submitted, events = await run_job(job_redis, pipeline, video)

    assert result["status"] == "completed"
    transcript = result["results"]["transcript"]
    assert (
        transcript["full_text"],
        transcript["language"],
        transcript["segments"],
        transcript["voice_chunks"],
        transcript["dropped_chunks"],
    ) == (
        "",
        "unknown",
        [],
        [{"chunk_index": 0, "start_s": 0.0, "end_s": chunk.end_s, "heard": "none"}],
        [],
    )
    assert posts == []
    assert detector.requests == 2 * [(chunk.samples.tobytes(), None)]
    assert [event["state"] for event in events] == ["queued", "running", "complete"]
    assert events[-1]["result"]["transcript_dropped_chunks"] == []
