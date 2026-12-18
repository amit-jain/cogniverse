"""End-to-end round-trip of the remote Whisper transcription path.

Spins up a real HTTP stub that mimics vLLM's
``/v1/audio/transcriptions`` multipart contract, routes a tiny audio
file through ``AudioTranscriptionStrategy`` → ``ProcessorManager`` URL
substitution → ``AudioProcessor.transcribe_audio``, and asserts both
the request shape sent to the pod and the response shape returned to
the pipeline.

This is the wiring-correctness test required by CLAUDE.md — it would
catch:
- A strategy that drops ``inference_service`` so the URL never gets
  resolved.
- A processor-manager substitution that picks the wrong service or
  forgets to ``pop`` the placeholder.
- An AudioProcessor remote path that ships the wrong body shape
  (e.g. JSON instead of multipart) or fails to parse the OpenAI-
  compatible response back into the dict the pipeline expects.
"""

from __future__ import annotations

import cgi
import io
import json
import logging
import math
import socket
import struct
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cogniverse_core.ingestion.exceptions import ContentProcessingError
from cogniverse_runtime.ingestion.processing_strategy_set import (
    ProcessingStrategySet,
)
from cogniverse_runtime.ingestion.processor_manager import ProcessorManager
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor
from cogniverse_runtime.ingestion.strategies import AudioTranscriptionStrategy
from tests.utils.voice_detection_http import ScriptedVoiceDetector

pytestmark = pytest.mark.integration


def _valid_wav_bytes(seconds: float = 0.2, rate: int = 16000) -> bytes:
    """A real 16 kHz mono PCM WAV the processor's pyav extraction can decode.

    The remote path re-encodes audio to 16 kHz mono before POSTing, so the
    fixture must supply genuinely decodable audio (not placeholder bytes).
    """
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(
        b"".join(
            struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * i / rate)))
            for i in range(int(seconds * rate))
        )
    )
    w.close()
    return buf.getvalue()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _WhisperStub(BaseHTTPRequestHandler):
    """Mimics vLLM's OpenAI-compatible ``/v1/audio/transcriptions``.

    Records each POST so the test can assert the multipart shape, then
    replies with a fixed transcript matching vLLM's verbose_json response.
    """

    captured_requests: list[dict] = []  # class-level, reset per test

    def log_message(self, format, *args):  # silence stderr
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            payload = json.dumps(
                {"data": [{"id": "openai/whisper-large-v3-turbo"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/health":
            payload = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/v1/audio/transcriptions":
            self.send_response(404)
            self.end_headers()
            return

        ctype = self.headers.get("content-type", "")
        length = int(self.headers.get("content-length", "0"))
        # cgi.FieldStorage is the stdlib multipart parser — fine for tests.
        env = {"REQUEST_METHOD": "POST", "CONTENT_TYPE": ctype}
        body_bytes = self.rfile.read(length)
        form = cgi.FieldStorage(
            fp=io.BytesIO(body_bytes),
            headers=self.headers,
            environ=env,
            keep_blank_values=True,
        )
        captured: dict = {}
        for key in form.keys():
            field = form[key]
            if getattr(field, "filename", None):
                captured[key] = {
                    "filename": field.filename,
                    "bytes": field.file.read(),
                }
            else:
                captured[key] = field.value
        _WhisperStub.captured_requests.append(captured)

        resp = {
            "text": "hello world",
            "language": captured.get("language") or "en",
            "duration": 0.2,
            "model": captured.get("model", "openai/whisper-large-v3-turbo"),
            "segments": [
                {"start": 0.0, "end": 0.08, "text": "hello"},
                {"start": 0.08, "end": 0.16, "text": " world"},
            ],
        }
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def stub_whisper():
    _WhisperStub.captured_requests = []
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _WhisperStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", _WhisperStub
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def detector():
    """A voice detector hearing clear speech in every chunk."""
    with ScriptedVoiceDetector() as running:
        yield running


def test_strategy_to_pod_roundtrip(stub_whisper, detector, tmp_path):
    """End-to-end: the strategy declares both services, the manager resolves
    their URLs, and the processor asks the detector, then the pod."""
    url, stub = stub_whisper

    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_valid_wav_bytes())

    strategy = AudioTranscriptionStrategy(
        model="base",
        language="en",
        inference_service="vllm_asr",
        voice_detection_service="clap_embed",
    )
    strategy_set = ProcessingStrategySet(transcription=strategy)
    manager = ProcessorManager(logging.getLogger("test"))
    manager.initialize_from_strategies(
        strategy_set, service_urls={"vllm_asr": url, "clap_embed": detector.url}
    )

    processor = manager.get_processor("audio")
    assert isinstance(processor, AudioProcessor)
    assert (processor.endpoint, processor.voice_endpoint) == (url, detector.url)

    transcript = processor.transcribe_audio(audio_path, output_dir=tmp_path)

    heard = [{"chunk_index": 0, "start_s": 0.0, "end_s": 0.2, "heard": "speech"}]
    assert [len(samples) for samples, _ in detector.requests] == [2 * 3200]
    assert (transcript["voice_chunks"], transcript["dropped_chunks"]) == (heard, [])

    assert [
        {key: value for key, value in sent.items() if key != "file"}
        for sent in stub.captured_requests
    ] == [
        {
            "model": "openai/whisper-large-v3-turbo",
            "response_format": response_format,
            "language": "en",
            "temperature": "0.0",
            "seed": "0",
        }
        for response_format in ("verbose_json", "json")
    ]
    assert [set(sent) for sent in stub.captured_requests] == [
        {"file", "model", "response_format", "language", "temperature", "seed"}
    ] * 2
    first, second = (sent["file"] for sent in stub.captured_requests)
    assert first == second
    assert first["filename"] == "clip.wav"
    posted = first["bytes"]
    assert posted[:4] == b"RIFF" and len(posted) > 44, (
        "remote path must POST re-encoded 16 kHz mono PCM WAV bytes"
    )

    assert transcript["full_text"] == "hello world"
    assert transcript["language"] == "en"
    assert transcript["video_id"] == "clip"
    # The length of the audio sent, as the server measures it too.
    assert transcript["duration"] == 0.2
    assert len(transcript["segments"]) == 2
    assert transcript["segments"][0] == {"start": 0.0, "end": 0.08, "text": "hello"}
    assert transcript["segments"][1] == {"start": 0.08, "end": 0.16, "text": "world"}

    written = Path(tmp_path) / "transcripts" / "clip_transcript.json"
    assert written.exists()
    on_disk = json.loads(written.read_text())
    assert on_disk["full_text"] == "hello world"
    assert (on_disk["voice_chunks"], on_disk["dropped_chunks"]) == (heard, [])


def test_a_clip_with_no_voice_never_reaches_the_pod(stub_whisper, detector, tmp_path):
    url, stub = stub_whisper
    detector.heard = lambda samples: "none"
    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_valid_wav_bytes())
    manager = ProcessorManager(logging.getLogger("test"))
    manager.initialize_from_strategies(
        ProcessingStrategySet(
            transcription=AudioTranscriptionStrategy(
                model="base",
                language="en",
                inference_service="vllm_asr",
                voice_detection_service="clap_embed",
            )
        ),
        service_urls={"vllm_asr": url, "clap_embed": detector.url},
    )

    transcript = manager.get_processor("audio").transcribe_audio(
        audio_path, output_dir=tmp_path
    )

    assert stub.captured_requests == []
    assert (
        transcript["full_text"],
        transcript["segments"],
        transcript["voice_chunks"],
        transcript["dropped_chunks"],
    ) == (
        "",
        [],
        [{"chunk_index": 0, "start_s": 0.0, "end_s": 0.2, "heard": "none"}],
        [],
    )


def test_a_strategy_without_its_detector_url_is_refused_at_startup(stub_whisper):
    url, _ = stub_whisper
    manager = ProcessorManager(logging.getLogger("test"))
    with pytest.raises(ValueError) as refused:
        manager.initialize_from_strategies(
            ProcessingStrategySet(
                transcription=AudioTranscriptionStrategy(
                    model="base",
                    language="en",
                    inference_service="vllm_asr",
                    voice_detection_service="clap_embed",
                )
            ),
            service_urls={"vllm_asr": url},
        )
    assert str(refused.value) == (
        "Processor 'audio' requests voice_detection_service='clap_embed' but no "
        "URL is configured. Deployed services: ['vllm_asr']."
    )


def test_language_auto_is_omitted_from_request(stub_whisper, detector, tmp_path):
    """When language='auto' the processor must NOT send the field; the pod
    treats absent ``language`` as detect. Sending the literal string
    'auto' would be interpreted as ISO-639-1 by the pod and silently
    return wrong-language transcripts."""
    url, stub = stub_whisper

    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_valid_wav_bytes())

    strategy = AudioTranscriptionStrategy(
        model="base",
        language="auto",
        inference_service="vllm_asr",
        voice_detection_service="clap_embed",
    )
    strategy_set = ProcessingStrategySet(transcription=strategy)
    manager = ProcessorManager(logging.getLogger("test"))
    manager.initialize_from_strategies(
        strategy_set, service_urls={"vllm_asr": url, "clap_embed": detector.url}
    )

    processor = manager.get_processor("audio")
    processor.transcribe_audio(audio_path, output_dir=tmp_path)

    sent = stub.captured_requests[0]
    assert "language" not in sent, (
        "language='auto' must be omitted; pod treats absence as auto-detect"
    )


def test_pod_500_raises_with_the_file_and_stage(stub_whisper, detector, tmp_path):
    """A pod-side 5xx raises ``ContentProcessingError`` naming the file and
    the transcription stage, with the HTTP error chained; nothing is written,
    so no downstream stage reads an empty transcript as a real one."""

    class _Failing(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self) -> None:
            body = b'{"data": [{"id": "openai/whisper-base"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"detail": "stub failure"}')

    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _Failing)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        audio_path = tmp_path / "clip.wav"
        audio_path.write_bytes(_valid_wav_bytes())

        processor = AudioProcessor(
            logging.getLogger("test"),
            model="base",
            endpoint=f"http://127.0.0.1:{port}",
            voice_endpoint=detector.url,
        )
        with pytest.raises(ContentProcessingError) as raised:
            processor.transcribe_audio(audio_path, output_dir=tmp_path)

        assert raised.value.args == (
            "500 Server Error: Internal Server Error for url: "
            f"http://127.0.0.1:{port}/v1/audio/transcriptions",
        )
        assert raised.value.context == {
            "original_type": "HTTPError",
            "content_path": str(audio_path),
            "stage": "transcription",
            "profile": None,
        }
        assert raised.value.__cause__.response.status_code == 500
        assert list((tmp_path / "transcripts").iterdir()) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
