"""Remote transcription authenticates against the ASR endpoint and the voice
detector's, each with its own endpoint's headers.

``AudioProcessor`` posted the audio multipart (and the ``/v1/models`` probe)
with no Authorization header, so a Modal-hosted Whisper answered 401; the
``transcribe_audio`` catch-all logged it and returned an empty transcript.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_core.common.models.whisper_transcription import wav_bytes
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

MODAL = "https://amit-jain--cogniverse-vllm-asr-inference.modal.run"
IN_CLUSTER = "http://cogniverse-vllm-asr:8000"
MODAL_VOICE = "https://amit-jain--cogniverse-clap-embed-inference.modal.run"
IN_CLUSTER_VOICE = "http://cogniverse-clap-embed:8080"
BEARER = {"Authorization": "Bearer real-bearer"}


def _tone_wav(seconds: float) -> bytes:
    """The extracted audio: a sound-bearing 16 kHz mono PCM16 WAV."""
    t = np.arange(round(seconds * 16000)) / 16000
    return wav_bytes((3000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16))


def _processor(endpoint: str, voice_endpoint: str = IN_CLUSTER_VOICE) -> AudioProcessor:
    return AudioProcessor(
        logging.getLogger("test"),
        language="en",
        endpoint=endpoint,
        voice_endpoint=voice_endpoint,
    )


def test_modal_endpoint_headers_carry_the_environment_bearer(monkeypatch):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "real-bearer")

    assert dict(_processor(MODAL).auth_headers()) == {
        "Authorization": "Bearer real-bearer"
    }


def test_in_cluster_endpoint_sends_no_credential(monkeypatch):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "real-bearer")

    assert dict(_processor(IN_CLUSTER).auth_headers()) == {}


def test_modal_endpoint_without_a_bearer_fails_naming_the_variable(monkeypatch):
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

    with pytest.raises(
        RuntimeError,
        match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
    ):
        _processor(MODAL).auth_headers()


RULE = "0123456789abcdef"


class _Response:
    status_code = 200

    def __init__(self, body: dict):
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._body


@pytest.mark.parametrize(
    "asr, voice, asr_headers, voice_headers",
    [
        (MODAL, MODAL_VOICE, BEARER, BEARER),
        (MODAL, IN_CLUSTER_VOICE, BEARER, {}),
        (IN_CLUSTER, MODAL_VOICE, {}, BEARER),
    ],
)
def test_every_remote_call_carries_its_own_endpoints_headers(
    monkeypatch, asr, voice, asr_headers, voice_headers
):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "real-bearer")
    monkeypatch.setattr(
        AudioProcessor, "_extract_audio_wav", staticmethod(lambda p: _tone_wav(1.5))
    )
    calls: list[tuple] = []

    def _get(url, headers=None, timeout=None):
        calls.append(("GET", url, dict(headers)))
        if url == f"{voice}/detect/voice/rule":
            return _Response({"rule": RULE})
        return _Response({"data": [{"id": "openai/whisper-large-v3"}]})

    def _post(url, data=None, files=None, json=None, headers=None, timeout=None):
        if json is not None:
            calls.append(("POST", url, dict(headers), sorted(json)))
            return _Response(
                {
                    "heard": "speech",
                    "voiced_s": 1.4,
                    "clear_s": 1.2,
                    "event_share": 0.9,
                    "rule": RULE,
                }
            )
        calls.append(("POST", url, dict(headers), data, sorted(files)))
        return _Response(
            {
                "text": " hello world ",
                "language": "en",
                "duration": 1.5,
                "segments": [{"start": 0.0, "end": 1.5, "text": " hello world "}],
            }
        )

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(requests, "post", _post)

    processor = _processor(asr, voice)
    rule = processor.voice_rule(Path("clip.mp4"))
    transcript = processor._transcribe_remote(Path("clip.mp4"), "clip", rule)

    assert calls == [
        ("GET", f"{voice}/detect/voice/rule", voice_headers),
        ("GET", f"{asr}/v1/models", asr_headers),
        ("POST", f"{voice}/detect/voice", voice_headers, ["audio_b64"]),
        (
            "POST",
            f"{asr}/v1/audio/transcriptions",
            asr_headers,
            {
                "model": "openai/whisper-large-v3",
                "response_format": "verbose_json",
                "language": "en",
                "temperature": "0.0",
                "seed": "0",
            },
            ["file"],
        ),
    ]
    assert transcript == {
        "video_id": "clip",
        "video_path": "clip.mp4",
        "model": "openai/whisper-large-v3",
        "language": "en",
        "duration": 1.5,
        "full_text": "hello world",
        "segments": [{"start": 0.0, "end": 1.5, "text": "hello world"}],
        "voice_chunks": [
            {"chunk_index": 0, "start_s": 0.0, "end_s": 1.5, "heard": "speech"}
        ],
        "dropped_chunks": [],
        "voice_rule": RULE,
    }


def test_a_modal_voice_detector_without_a_bearer_fails_naming_the_variable(
    monkeypatch,
):
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    monkeypatch.setattr(
        AudioProcessor, "_extract_audio_wav", staticmethod(lambda p: _tone_wav(1.5))
    )
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, headers=None, timeout=None: _Response(
            {"data": [{"id": "openai/whisper-large-v3"}]}
        ),
    )
    posted: list[str] = []
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: posted.append(url))
    processor = _processor(IN_CLUSTER, MODAL_VOICE)

    for call in (
        lambda: processor.voice_rule(Path("clip.mp4")),
        lambda: processor._transcribe_remote(Path("clip.mp4"), "clip", RULE),
    ):
        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            call()

    assert posted == []


@pytest.mark.parametrize(
    "endpoint, voice_endpoint, message",
    [
        (
            IN_CLUSTER,
            None,
            f"Remote transcription at {IN_CLUSTER} needs a voice detector: set "
            "inference_services.voice_detection on the profile",
        ),
        (
            None,
            IN_CLUSTER_VOICE,
            f"The voice detector at {IN_CLUSTER_VOICE} is asked by remote "
            "transcription only: set inference_services.transcription on the "
            "profile",
        ),
    ],
)
def test_a_processor_with_one_endpoint_and_not_the_other_is_refused(
    endpoint, voice_endpoint, message
):
    with pytest.raises(ValueError) as refused:
        AudioProcessor(
            logging.getLogger("test"), endpoint=endpoint, voice_endpoint=voice_endpoint
        )

    assert refused.value.args == (message,)


def test_from_config_reads_both_endpoints():
    processor = AudioProcessor.from_config(
        {
            "model": "openai/whisper-large-v3-turbo",
            "language": "en",
            "endpoint": IN_CLUSTER,
            "voice_endpoint": IN_CLUSTER_VOICE,
        },
        logging.getLogger("test"),
    )

    assert (
        processor.model,
        processor.language,
        processor.endpoint,
        processor.voice_endpoint,
    ) == ("openai/whisper-large-v3-turbo", "en", IN_CLUSTER, IN_CLUSTER_VOICE)
