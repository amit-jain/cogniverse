"""Integration tests for the live-path pipeline cache wiring (Piece B).

Drives the real ``ProcessingStrategySet`` strategy methods against a real
``PipelineArtifactCache`` + filesystem backend on disk. The "fresh pod"
scenario shares the cache backend dir but uses a new ``profile_output_dir`` —
proving a second pod skips extraction (cache hit) and rehydrates keyframe
image files to its own disk so downstream steps can open them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import threading
import time
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from cogniverse_core.common.cache.base import CacheConfig, CacheManager
from cogniverse_core.common.cache.pipeline_cache import PipelineArtifactCache
from cogniverse_core.ingestion.exceptions import (
    ContentProcessingError,
    is_transient_failure,
)
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
from cogniverse_runtime.ingestion.processing_strategy_set import ProcessingStrategySet
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor
from cogniverse_runtime.ingestion.processors.chunk_description_processor import (
    ChunkDescriptionProcessor,
)
from cogniverse_runtime.ingestion.strategies import ChunkDescriptionStrategy
from tests.system.minio_test_manager import MinIOTestManager
from tests.utils.voice_detection_http import SCRIPTED_RULE, ScriptedVoiceDetector

pytestmark = pytest.mark.integration


def _docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


@pytest.fixture(scope="module")
def minio():
    if not _docker_available():
        pytest.skip("Docker not available")
    manager = MinIOTestManager()
    instance = manager.start()
    try:
        yield instance
    finally:
        manager.stop()


def _s3_backend(instance, bucket):
    return {
        "backend_type": "s3",
        "endpoint": instance.endpoint,
        "access_key": instance.access_key,
        "secret_key": instance.secret_key,
        "bucket": bucket,
        "key_prefix": "pipeline/",
        "serialization_format": "pickle",
        "priority": 1,
        "enabled": True,
    }


TRANSCRIPT = {
    "text": "hello world",
    "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
    "voice_rule": None,
}
DESCRIPTIONS = {"frame_descriptions": {"0": "a frame"}, "model": "vlm"}


def _make_pipeline(
    cache_dir: Path,
    output_dir: Path,
    extra_backends: list | None = None,
    audio: AudioProcessor | None = None,
) -> VideoIngestionPipeline:
    """A real pipeline instance wired to a shared filesystem cache backend.

    Two pipelines built with the same ``cache_dir`` but different
    ``output_dir`` model two pods sharing one cache tier. ``extra_backends``
    appends lower-priority tiers (e.g. an S3/MinIO L2) shared across pods.
    ``audio`` is the pipeline's audio processor: one transcribing in-process,
    with no voice detector, when none is given.
    """
    manager = CacheManager(
        CacheConfig(
            backends=[
                {
                    "backend_type": "structured_filesystem",
                    "base_path": str(cache_dir),
                    "serialization_format": "pickle",
                    "priority": 0,
                    "enable_ttl": False,
                    "cleanup_on_startup": False,
                }
            ]
            + (extra_backends or []),
            default_ttl=0,
        )
    )
    pipe = VideoIngestionPipeline.__new__(VideoIngestionPipeline)
    pipe.retain_job_scratch = False
    pipe.cache = PipelineArtifactCache(manager, ttl=0, profile="testprof")
    pipe.schema_name = "testprof"
    pipe.profile_output_dir = output_dir
    pipe.logger = logging.getLogger("test_pipeline_cache")
    pipe.config = types.SimpleNamespace(
        keyframe_threshold=0.999,
        max_frames_per_video=3000,
        vlm_batch_size=500,
        extract_keyframes=True,
        transcribe_audio=True,
        generate_descriptions=True,
    )
    pipe.app_config = {
        "backend": {
            "profiles": {
                "testprof": {
                    "pipeline_config": {"keyframe_strategy": "fps", "keyframe_fps": 1.0}
                }
            }
        }
    }
    # NOTE: deliberately do NOT set ``audio_transcriber`` — the real
    # VideoIngestionPipeline never sets that attribute, so the cache-kwargs
    # helpers must resolve the audio model from the processor manager. Setting
    # it here would mask the AttributeError the live path hit in e2e.
    pipe.processor_manager = _FakeProcessorManager(
        vlm=types.SimpleNamespace(vlm_endpoint="http://vlm"),
        audio=audio
        or AudioProcessor(logging.getLogger("test_pipeline_cache"), model="base"),
    )
    return pipe


class _FakeProcessorManager:
    def __init__(self, **procs):
        self._procs = procs

    def get_processor(self, name):
        return self._procs.get(name)


class _FakeKeyframeProcessor:
    def __init__(self):
        self.calls = 0

    def extract_keyframes(self, video_path, output_dir):
        self.calls += 1
        kf_dir = Path(output_dir) / "keyframes" / Path(video_path).stem
        kf_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{Path(video_path).stem}_keyframe_0000.jpg"
        fpath = kf_dir / filename
        cv2.imwrite(str(fpath), np.full((4, 4, 3), 9, dtype=np.uint8))
        return {
            "keyframes": [
                {
                    "frame_number": 0,
                    "timestamp": 0.0,
                    "filename": filename,
                    "path": str(fpath),
                }
            ],
            "metadata": {"total_keyframes": 1},
        }


class _FakeAudioProcessor:
    def __init__(self):
        self.calls = 0

    def transcribe_audio(self, video_path, output_dir, _language):
        self.calls += 1
        return dict(TRANSCRIPT)


class _SegStrategy:
    def get_required_processors(self):
        return {"keyframe": {}}


class _TranscriptionStrategy:
    def get_required_processors(self):
        return {"audio": {}}


class _DescriptionStrategy:
    def __init__(self):
        self.calls = 0

    def get_required_processors(self):
        return {"vlm": {}}

    async def generate_descriptions(self, frames_metadata, video_path, ctx, opts):
        self.calls += 1
        return dict(DESCRIPTIONS)


@pytest.fixture
def video(tmp_path):
    v = tmp_path / "v1.mp4"
    v.write_bytes(b"\x00")
    return v


@pytest.mark.asyncio
async def test_keyframes_hit_skips_extraction_and_rehydrates_on_fresh_pod(
    tmp_path, video
):
    cache_dir = tmp_path / "cache"
    pss = ProcessingStrategySet()
    seg = _SegStrategy()
    kf_proc = _FakeKeyframeProcessor()
    pm = _FakeProcessorManager(keyframe=kf_proc)

    # Pod 1 — extracts and caches
    pipe1 = _make_pipeline(cache_dir, tmp_path / "pod1")
    r1 = await pss._process_segmentation(seg, video, pm, pipe1)
    assert kf_proc.calls == 1
    assert len(r1["keyframes"]["keyframes"]) == 1
    assert Path(r1["keyframes"]["keyframes"][0]["path"]).exists()

    # Pod 2 — fresh output dir, shared cache: must hit, not re-extract
    pipe2 = _make_pipeline(cache_dir, tmp_path / "pod2")
    r2 = await pss._process_segmentation(seg, video, pm, pipe2)
    assert kf_proc.calls == 1  # extraction NOT repeated — served from cache
    kf = r2["keyframes"]["keyframes"][0]
    # frame file rehydrated under pod2's dir and path repointed there
    assert Path(kf["path"]).exists()
    assert str(tmp_path / "pod2") in kf["path"]


@pytest.mark.asyncio
async def test_transcript_hit_skips_transcription_on_fresh_pod(tmp_path, video):
    cache_dir = tmp_path / "cache"
    pss = ProcessingStrategySet()
    strat = _TranscriptionStrategy()
    audio_proc = _FakeAudioProcessor()
    pm = _FakeProcessorManager(audio=audio_proc)

    pipe1 = _make_pipeline(cache_dir, tmp_path / "pod1")
    r1 = await pss._process_transcription(strat, video, pm, pipe1, {})
    assert audio_proc.calls == 1
    assert r1["transcript"] == TRANSCRIPT

    pipe2 = _make_pipeline(cache_dir, tmp_path / "pod2")
    r2 = await pss._process_transcription(strat, video, pm, pipe2, {})
    assert audio_proc.calls == 1  # cache hit, no re-transcription
    assert r2["transcript"] == TRANSCRIPT


@pytest.mark.asyncio
async def test_cache_outage_fails_the_step_instead_of_recomputing(tmp_path, video):
    import socket

    from cogniverse_core.common.cache import CacheBackendError

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    pss = ProcessingStrategySet()
    audio_proc = _FakeAudioProcessor()
    pm = _FakeProcessorManager(audio=audio_proc)
    pipe = _make_pipeline(
        tmp_path / "cache",
        tmp_path / "pod1",
        extra_backends=[
            {
                "backend_type": "s3",
                "endpoint": f"http://127.0.0.1:{dead_port}",
                "access_key": "k",
                "secret_key": "s",
                "bucket": "never-created",
                "key_prefix": "pipeline/",
                "priority": 1,
            }
        ],
    )
    expected_key = pipe.cache._generate_artifact_key(
        pipe.cache._generate_video_key(str(video)),
        "transcript",
        model="base",
        lang="auto",
    )

    with pytest.raises(CacheBackendError) as exc_info:
        await pss._process_transcription(_TranscriptionStrategy(), video, pm, pipe, {})

    assert exc_info.value.backend == "S3CacheBackend"
    assert exc_info.value.key == expected_key
    assert f"127.0.0.1:{dead_port}" in str(exc_info.value)
    assert audio_proc.calls == 0


@pytest.mark.asyncio
async def test_transcript_is_cached_and_served(tmp_path, video):
    pipe = _make_pipeline(tmp_path / "cache", tmp_path / "pod1")

    assert await pipe.get_cached_transcript(video) is None

    await pipe.set_cached_transcript(video, TRANSCRIPT)
    assert await pipe.get_cached_transcript(video) == TRANSCRIPT


@pytest.mark.asyncio
async def test_descriptions_hit_skips_vlm_on_fresh_pod(tmp_path, video):
    cache_dir = tmp_path / "cache"
    pss = ProcessingStrategySet()
    strat = _DescriptionStrategy()
    pm = _FakeProcessorManager(vlm=types.SimpleNamespace(vlm_endpoint="http://vlm"))

    pipe1 = _make_pipeline(cache_dir, tmp_path / "pod1")
    r1 = await pss._process_description(strat, video, pm, pipe1, {"keyframes": {}})
    assert strat.calls == 1
    assert r1["descriptions"] == DESCRIPTIONS

    pipe2 = _make_pipeline(cache_dir, tmp_path / "pod2")
    r2 = await pss._process_description(strat, video, pm, pipe2, {"keyframes": {}})
    assert strat.calls == 1  # cache hit, VLM not re-run
    assert r2["descriptions"] == DESCRIPTIONS


@pytest.fixture
def chat_endpoint():
    """A vision chat endpoint answering each request with how many images it
    held and which request it was."""
    posts: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload: dict) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._send({"data": [{"id": "describer"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            images = len(body["messages"][0]["content"]) - 1
            posts.append(images)
            written = f"{images} frames, request {len(posts)}"
            self._send({"choices": [{"message": {"content": written}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", posts
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.mark.asyncio
async def test_chunk_descriptions_are_served_from_the_cache_to_a_fresh_pod(
    tmp_path, chat_endpoint
):
    url, posts = chat_endpoint
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "color=blue:size=64x64:rate=5:duration=4"]
        + ["-y", str(clip)],
        capture_output=True,
        check=True,
    )
    cache_dir = tmp_path / "cache"
    results = {
        "single_vector_processing": {
            "segments": [{"segment_id": 0, "start_time": 0.0, "end_time": 4.0}]
        }
    }
    pss = ProcessingStrategySet()
    strategy = ChunkDescriptionStrategy(inference_service="vllm_llm_student")

    async def describe(pod: str, frames: int):
        pipe = _make_pipeline(cache_dir, tmp_path / pod)
        pipe.processor_manager = _FakeProcessorManager(
            chunk_description=ChunkDescriptionProcessor(
                logging.getLogger("test_pipeline_cache"),
                endpoint=url,
                service_name="vllm_llm_student",
                frames=frames,
            )
        )
        described = await pss._process_description(
            strategy, clip, pipe.processor_manager, pipe, results
        )
        return described["descriptions"]

    first = await describe("pod1", 4)
    fresh_pod = await describe("pod2", 4)
    other_frame_count = await describe("pod3", 2)

    assert first == {
        "video_id": "clip",
        "descriptions": {"0": "4 frames, request 1"},
    }
    assert fresh_pod == first
    assert other_frame_count == {
        "video_id": "clip",
        "descriptions": {"0": "2 frames, request 2"},
    }
    assert posts == [4, 2]

    # Frame descriptions from the same endpoint are another cache entry.
    frames_pipe = _make_pipeline(cache_dir, tmp_path / "pod4")
    frames_pipe.processor_manager = _FakeProcessorManager(
        vlm=types.SimpleNamespace(vlm_endpoint=url)
    )
    assert await frames_pipe.get_cached_descriptions(clip) is None


@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_keyframes_wiring_hits_shared_l2_on_fresh_pod(minio, tmp_path, video):
    bucket = f"cache-{uuid.uuid4().hex[:8]}"
    pss = ProcessingStrategySet()
    seg = _SegStrategy()
    kf_proc = _FakeKeyframeProcessor()
    pm = _FakeProcessorManager(keyframe=kf_proc)

    # Pod 1: extract + cache through L1(local) + L2(shared MinIO)
    pipe1 = _make_pipeline(
        tmp_path / "pod1",
        tmp_path / "pod1out",
        extra_backends=[_s3_backend(minio, bucket)],
    )
    r1 = await pss._process_segmentation(seg, video, pm, pipe1)
    assert kf_proc.calls == 1
    assert len(r1["keyframes"]["keyframes"]) == 1

    # Pod 2: fresh empty L1, SAME shared MinIO L2 bucket
    pipe2 = _make_pipeline(
        tmp_path / "pod2_empty",
        tmp_path / "pod2out",
        extra_backends=[_s3_backend(minio, bucket)],
    )
    r2 = await pss._process_segmentation(seg, video, pm, pipe2)

    assert kf_proc.calls == 1  # NOT re-extracted — served from shared MinIO L2
    kf = r2["keyframes"]["keyframes"][0]
    assert Path(kf["path"]).exists()  # frame rehydrated to pod2's own disk
    assert str(tmp_path / "pod2out") in kf["path"]
    # the hit was served by the S3/MinIO (L2) backend, not the empty L1
    s3 = pipe2.cache.cache.backends[1]
    assert s3.__class__.__name__ == "S3CacheBackend"
    assert (await s3.get_stats())["hits"] >= 1


OTHER_RULE = "00000000000000bb"


def _detected(detector: ScriptedVoiceDetector) -> AudioProcessor:
    """The audio processor of a profile whose voice detector is ``detector``."""
    return AudioProcessor(
        logging.getLogger("test_pipeline_cache"),
        model="base",
        endpoint="http://speech-to-text.invalid:8000",
        voice_endpoint=detector.url,
    )


def _made_under(rule: str, text: str) -> dict:
    return {"text": text, "segments": [], "voice_rule": rule}


@pytest.mark.asyncio
async def test_a_transcript_is_served_only_while_the_detector_holds_its_rule(
    tmp_path, video
):
    """The detector keeps its address and changes its rule: the pipeline's
    lookup misses the transcript the old rule made and serves it again once
    the detector is back on that rule."""
    old, new = (
        _made_under(SCRIPTED_RULE, "old limits"),
        _made_under(OTHER_RULE, "new limits"),
    )
    with ScriptedVoiceDetector() as detector:
        pipe = _make_pipeline(
            tmp_path / "cache", tmp_path / "pod1", audio=_detected(detector)
        )
        missed = await pipe.get_cached_transcript(video)
        await pipe.set_cached_transcript(video, old)
        served = await pipe.get_cached_transcript(video)
        detector.rule = OTHER_RULE
        after_change = await pipe.get_cached_transcript(video)
        await pipe.set_cached_transcript(video, new)
        under_new = await pipe.get_cached_transcript(video)
        detector.rule = SCRIPTED_RULE
        back = await pipe.get_cached_transcript(video)

        assert (missed, served, after_change, under_new, back) == (
            None,
            old,
            None,
            new,
            old,
        )
        # One rule request per lookup; storing asks the transcript, not the detector.
        assert detector.rule_requests == [None] * 5
        assert detector.requests == []


@pytest.mark.asyncio
async def test_a_changed_rule_transcribes_again_and_keeps_both_transcripts(
    tmp_path, video
):
    class _Transcribing:
        """Transcribes as the detector's rule at the time dictates."""

        def __init__(self, detector):
            self.detector = detector
            self.calls = 0

        def transcribe_audio(self, video_path, output_dir, _cache):
            self.calls += 1
            return _made_under(self.detector.rule, f"run {self.calls}")

    pss = ProcessingStrategySet()
    strat = _TranscriptionStrategy()
    with ScriptedVoiceDetector() as detector:
        pipe = _make_pipeline(
            tmp_path / "cache", tmp_path / "pod1", audio=_detected(detector)
        )
        transcribing = _Transcribing(detector)
        pm = _FakeProcessorManager(audio=transcribing)
        first = await pss._process_transcription(strat, video, pm, pipe, {})
        hit = await pss._process_transcription(strat, video, pm, pipe, {})
        detector.rule = OTHER_RULE
        changed = await pss._process_transcription(strat, video, pm, pipe, {})
        hit_again = await pss._process_transcription(strat, video, pm, pipe, {})

    assert [r["transcript"] for r in (first, hit, changed, hit_again)] == [
        _made_under(SCRIPTED_RULE, "run 1"),
        _made_under(SCRIPTED_RULE, "run 1"),
        _made_under(OTHER_RULE, "run 2"),
        _made_under(OTHER_RULE, "run 2"),
    ]
    assert transcribing.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "transient"), [(503, True), (404, False)])
async def test_a_detector_naming_no_rule_fails_the_step_without_a_lookup(
    tmp_path, video, status, transient
):
    pss = ProcessingStrategySet()
    audio_proc = _FakeAudioProcessor()
    pm = _FakeProcessorManager(audio=audio_proc)
    with ScriptedVoiceDetector() as detector:
        pipe = _make_pipeline(
            tmp_path / "cache", tmp_path / "pod1", audio=_detected(detector)
        )
        await pipe.set_cached_transcript(video, _made_under(SCRIPTED_RULE, "cached"))
        detector.rule_fail_status = status

        with pytest.raises(ContentProcessingError) as raised:
            await pss._process_transcription(
                _TranscriptionStrategy(), video, pm, pipe, {}
            )

        assert (raised.value.args[0], raised.value.context) == (
            "Required transcription failed: the voice detector at "
            f"{detector.url}/detect/voice/rule named no rule: HTTP {status}: "
            '{"detail":"detector failing"}',
            {
                "content_path": str(video),
                "stage": "voice_detection",
                "profile": "testprof",
            },
        )
        assert is_transient_failure(raised.value) is transient
        # No rule, so neither the cached transcript nor a new one.
        assert audio_proc.calls == 0


@pytest.mark.asyncio
async def test_concurrent_lookups_wait_for_the_rule_off_the_event_loop(tmp_path):
    """Eight lookups while the detector takes 0.5 s to name its rule: each
    gets its own video's transcript and the loop keeps running meanwhile."""
    videos = []
    for index in range(8):
        path = tmp_path / f"v{index}.mp4"
        path.write_bytes(bytes([index]))
        videos.append(path)
    with ScriptedVoiceDetector() as detector:
        pipe = _make_pipeline(
            tmp_path / "cache", tmp_path / "pod1", audio=_detected(detector)
        )
        for index, path in enumerate(videos):
            await pipe.set_cached_transcript(
                path, _made_under(SCRIPTED_RULE, f"video {index}")
            )
        detector.rule_delay_s = 0.5
        gaps = []

        async def tick():
            last = time.monotonic()
            while True:
                await asyncio.sleep(0.01)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        ticking = asyncio.create_task(tick())
        started = time.monotonic()
        served = await asyncio.gather(
            *(pipe.get_cached_transcript(path) for path in videos)
        )
        waited = time.monotonic() - started
        ticking.cancel()

        assert served == [
            _made_under(SCRIPTED_RULE, f"video {index}") for index in range(8)
        ]
        assert detector.rule_requests == [None] * 8
        # Together, not one 0.5 s wait after another, and no tick held up.
        assert 0.5 <= waited < 2.0
        assert max(gaps) < 0.25
