"""Ask the sound-embedding service what a transcription chunk carries.

``POST {endpoint}/detect/voice`` takes one chunk (16 kHz mono WAV of at most
30 s) and answers ``{"heard", "voiced_s", "clear_s", "event_share"}``. A
request that fails, times out or is answered with anything else raises
``VoiceDetectionError``: no answer is never read as "no voice". The error's
cause is the transport error or the ``requests.HTTPError`` holding the
response, so ``is_transient_failure`` tells an outage from a refusal.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Callable, Mapping, Optional

import requests

from cogniverse_core.common.models.whisper_transcription import (
    HEARD_LEVELS,
    AudioChunk,
    VoiceDetector,
    VoiceHeard,
)

VOICE_DETECTION_PATH = "/detect/voice"
# One chunk's wait for its answer. Measured on the service's two CPUs for a
# 30 s chunk: 0.27 s alone, at most 1.5 s with eight in flight and 2.2 s with
# two five-minute clips being embedded beside them.
VOICE_DETECTION_TIMEOUT_S = 60.0
_MEASURES = ("voiced_s", "clear_s", "event_share")


class VoiceDetectionError(RuntimeError):
    """The voice detector gave no answer for a chunk."""

    def __init__(self, url: str, chunk: AudioChunk, reason: str) -> None:
        self.url = url
        self.chunk_index = chunk.index
        self.start_s = chunk.start_s
        self.end_s = chunk.end_s
        self.reason = reason
        super().__init__(
            f"voice detection at {url} gave no answer for chunk {chunk.index} "
            f"({chunk.start_s:.2f}-{chunk.end_s:.2f}s): {reason}"
        )


def remote_voice_detector(
    endpoint: str,
    headers: Mapping[str, str],
    *,
    post: Optional[Callable[..., Any]] = None,
    timeout_s: Optional[float] = None,
) -> VoiceDetector:
    """The detector at ``endpoint``, asked once per call.

    ``post`` sends the request (``requests.post``, or a session's ``post``
    carrying ``headers`` itself). Each request waits ``timeout_s``, or
    ``VOICE_DETECTION_TIMEOUT_S`` when none is given.
    """
    url = f"{endpoint.rstrip('/')}{VOICE_DETECTION_PATH}"

    def detect_voice(chunk: AudioChunk) -> VoiceHeard:
        payload = {"audio_b64": base64.b64encode(chunk.wav()).decode("ascii")}
        try:
            response = (post or requests.post)(
                url,
                json=payload,
                headers=dict(headers),
                timeout=VOICE_DETECTION_TIMEOUT_S if timeout_s is None else timeout_s,
            )
        except requests.RequestException as exc:
            raise VoiceDetectionError(
                url, chunk, f"{type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code != 200:
            raise VoiceDetectionError(
                url, chunk, f"HTTP {response.status_code}: {response.text[:500]}"
            ) from requests.HTTPError(
                f"HTTP {response.status_code} for url: {url}", response=response
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise VoiceDetectionError(
                url, chunk, f"the answer is not JSON: {response.text[:200]!r}"
            ) from exc
        return _voice_heard(body, url, chunk)

    return detect_voice


def _voice_heard(body: Any, url: str, chunk: AudioChunk) -> VoiceHeard:
    if not isinstance(body, dict):
        raise VoiceDetectionError(
            url, chunk, f"the answer is not a JSON object: {body!r}"
        )
    heard = body.get("heard")
    if heard not in HEARD_LEVELS:
        raise VoiceDetectionError(
            url, chunk, f"heard is {heard!r}, not one of {list(HEARD_LEVELS)}"
        )
    for name in _MEASURES:
        value = body.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise VoiceDetectionError(
                url, chunk, f"{name} is {value!r}, not a number of at least 0"
            )
    return VoiceHeard(
        heard=heard,
        voiced_s=float(body["voiced_s"]),
        clear_s=float(body["clear_s"]),
        event_share=float(body["event_share"]),
    )
