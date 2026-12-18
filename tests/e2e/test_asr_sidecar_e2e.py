"""Real ASR sidecar e2e — drives ``AudioProcessor`` remote path against
the cluster's ``cogniverse-vllm-asr`` pod, each chunk heard first by the
voice detector on ``cogniverse-clap-embed``.

Replaces the in-tree ``ThreadingHTTPServer`` stub that mimicked vLLM's
contract: this test hits the actual vLLM whisper deployment so model
behavior, multipart parsing, and OpenAI-compatible response handling
are all exercised end-to-end.

Requires:
- ``cogniverse up`` running with ``inference.vllm_asr.enabled=true`` and
  ``inference.clap_embed.enabled=true``.
- ``kubectl`` reachable in PATH.

Service exposure: the chart leaves ``cogniverse-vllm-asr`` as ClusterIP
(no NodePort) so the fixture below opens a session-scoped
``kubectl port-forward`` to a local high port.
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx
import pytest

from cogniverse_core.common.models.voice_detection import voice_detection_rule
from cogniverse_core.common.models.whisper_transcription import (
    pcm16_wav_samples,
    split_for_whisper,
)
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor
from tests.e2e.cluster import KUBECTL_CONTEXT

pytestmark = [pytest.mark.e2e]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _forwarded(service: str, ready_path: str) -> Iterator[str]:
    """A ``kubectl port-forward`` to ``service`` port 8000; yields its local
    URL once ``ready_path`` answers 200."""
    if shutil.which("kubectl") is None:
        pytest.fail(f"kubectl is required to reach {service}")

    probe = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "get",
            "svc",
            service,
            "-o",
            "name",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if probe.returncode != 0:
        pytest.fail(
            f"{service} service is absent from namespace cogniverse: "
            f"{probe.stderr.strip()[:500]}"
        )

    local_port = _free_port()
    proc = subprocess.Popen(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "port-forward",
            f"svc/{service}",
            f"{local_port}:8000",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{local_port}"
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                resp = httpx.get(f"{url}{ready_path}", timeout=2.0)
                if resp.status_code == 200:
                    break
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError):
                pass
            time.sleep(1)
        else:
            pytest.fail(
                f"port-forward to {service} did not become reachable on {url} "
                "within 30s"
            )
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="session")
def asr_sidecar_url():
    with _forwarded("cogniverse-vllm-asr", "/v1/models") as url:
        yield url


@pytest.fixture(scope="session")
def voice_detector_url():
    with _forwarded("cogniverse-clap-embed", "/health") as url:
        yield url


# 126 s of narration: five chunks of clear speech.
SPEECH_CLIP = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "testset"
    / "evaluation"
    / "sample_videos"
    / "v_-IMXSEIabMM.mp4"
)
MODEL = "openai/whisper-large-v3-turbo"


def test_audio_processor_remote_against_cluster_sidecar(
    asr_sidecar_url, voice_detector_url, tmp_path
):
    """End-to-end: ``AudioProcessor`` asks the cluster's voice detector about
    each chunk of a narrated clip and transcribes all five on the cluster's
    vLLM ASR pod."""
    samples = pcm16_wav_samples(AudioProcessor._extract_audio_wav(SPEECH_CLIP))
    chunks = split_for_whisper(samples)
    started = time.perf_counter()

    processor = AudioProcessor(
        logging.getLogger("test"),
        model=MODEL,
        language="en",
        endpoint=asr_sidecar_url,
        voice_endpoint=voice_detector_url,
    )
    transcript = processor.transcribe_audio(SPEECH_CLIP, output_dir=tmp_path)
    elapsed = time.perf_counter() - started

    assert set(transcript) == {
        "video_id",
        "video_path",
        "model",
        "language",
        "duration",
        "full_text",
        "segments",
        "transcription_time",
        "voice_chunks",
        "dropped_chunks",
        "voice_rule",
    }, transcript
    assert transcript["voice_rule"] == voice_detection_rule(voice_detector_url, {})
    assert len(chunks) == 5
    assert transcript["voice_chunks"] == [
        {
            "chunk_index": chunk.index,
            "start_s": chunk.start_s,
            "end_s": chunk.end_s,
            "heard": "speech",
        }
        for chunk in chunks
    ]
    assert transcript["dropped_chunks"] == [], transcript
    assert transcript["video_id"] == SPEECH_CLIP.stem
    assert transcript["video_path"] == str(SPEECH_CLIP)
    assert transcript["language"] == "en"
    assert transcript["model"] == MODEL, transcript
    assert transcript["duration"] == len(samples) / 16000
    # Every chunk's words are in the transcript, timed inside the chunk.
    for chunk in chunks:
        inside = [
            segment
            for segment in transcript["segments"]
            if chunk.start_s <= segment["start"] < chunk.end_s
        ]
        assert inside != [], chunk.index
        assert all(
            chunk.start_s <= segment["end"] <= chunk.end_s + 1e-6 for segment in inside
        )
    assert transcript["full_text"] == " ".join(
        segment["text"] for segment in transcript["segments"]
    )
    assert 0.0 <= transcript["transcription_time"] <= elapsed, transcript

    written = tmp_path / "transcripts" / f"{SPEECH_CLIP.stem}_transcript.json"
    assert json.loads(written.read_text()) == transcript
