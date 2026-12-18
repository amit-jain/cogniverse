"""Ask the sound-embedding service what a transcription chunk carries.

``POST {endpoint}/detect/voice`` takes one chunk (16 kHz mono WAV of at most
30 s) and answers ``{"heard", "voiced_s", "clear_s", "event_share", "rule"}``.
A request that fails, times out or is answered with anything else raises
``VoiceDetectionError``: no answer is never read as "no voice". The error's
cause is the transport error or the ``requests.HTTPError`` holding the
response, so ``is_transient_failure`` tells an outage from a refusal.

``rule`` is the digest of the limits and models the answer was made under;
``GET {endpoint}/detect/voice/rule`` answers the one the detector holds now
(``voice_detection_rule``). A transcript is cached under it, so a detector
that changes how it answers is not served transcripts its old rule made.
"""

from __future__ import annotations

import base64
import math
import re
from typing import Any, Callable, Mapping, Optional, Set

import requests

from cogniverse_core.common.models.whisper_transcription import (
    HEARD_LEVELS,
    AudioChunk,
    VoiceHeard,
)

VOICE_DETECTION_PATH = "/detect/voice"
VOICE_RULE_PATH = "/detect/voice/rule"
VOICE_RULE_TIMEOUT_S = 60.0
_RULE = re.compile(r"[0-9a-f]{16}")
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


class VoiceRuleError(RuntimeError):
    """The voice detector did not name the rule it answers under."""

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        self.reason = reason
        super().__init__(f"the voice detector at {url} named no rule: {reason}")


def voice_detection_rule(
    endpoint: str,
    headers: Mapping[str, str],
    *,
    get: Optional[Callable[..., Any]] = None,
    timeout_s: Optional[float] = None,
) -> str:
    """The digest of the rule the detector at ``endpoint`` answers under now.

    ``get`` sends the request (``requests.get``, or a session's ``get``
    carrying ``headers`` itself) and waits ``timeout_s``, or
    ``VOICE_RULE_TIMEOUT_S`` when none is given.

    Raises:
        VoiceRuleError: the request failed, timed out or was answered with
            anything but a rule; its cause is the transport error or the
            ``requests.HTTPError`` holding the response.
    """
    url = f"{endpoint.rstrip('/')}{VOICE_RULE_PATH}"
    try:
        response = (get or requests.get)(
            url,
            headers=dict(headers),
            timeout=VOICE_RULE_TIMEOUT_S if timeout_s is None else timeout_s,
        )
    except requests.RequestException as exc:
        raise VoiceRuleError(url, f"{type(exc).__name__}: {exc}") from exc
    if response.status_code != 200:
        raise VoiceRuleError(
            url, f"HTTP {response.status_code}: {response.text[:500]}"
        ) from requests.HTTPError(
            f"HTTP {response.status_code} for url: {url}", response=response
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise VoiceRuleError(
            url, f"the answer is not JSON: {response.text[:200]!r}"
        ) from exc
    rule = body.get("rule") if isinstance(body, dict) else None
    if not _is_rule(rule):
        raise VoiceRuleError(url, f"rule is {rule!r}, not 16 hex digits")
    return rule


class RemoteVoiceDetector:
    """The detector at ``endpoint``, asked once per call.

    ``post`` sends the request (``requests.post``, or a session's ``post``
    carrying ``headers`` itself). Each request waits ``timeout_s``, or
    ``VOICE_DETECTION_TIMEOUT_S`` when none is given. ``rules`` holds the rule
    of every answer so far.
    """

    def __init__(
        self,
        endpoint: str,
        headers: Mapping[str, str],
        *,
        post: Optional[Callable[..., Any]] = None,
        timeout_s: Optional[float] = None,
    ) -> None:
        self.url = f"{endpoint.rstrip('/')}{VOICE_DETECTION_PATH}"
        self.rules: Set[str] = set()
        self._headers = dict(headers)
        self._post = post
        self._timeout_s = VOICE_DETECTION_TIMEOUT_S if timeout_s is None else timeout_s

    def __call__(self, chunk: AudioChunk) -> VoiceHeard:
        url = self.url
        payload = {"audio_b64": base64.b64encode(chunk.wav()).decode("ascii")}
        try:
            response = (self._post or requests.post)(
                url,
                json=payload,
                headers=dict(self._headers),
                timeout=self._timeout_s,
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
        heard = _voice_heard(body, url, chunk)
        self.rules.add(body["rule"])
        return heard


def remote_voice_detector(
    endpoint: str,
    headers: Mapping[str, str],
    *,
    post: Optional[Callable[..., Any]] = None,
    timeout_s: Optional[float] = None,
) -> RemoteVoiceDetector:
    """A ``RemoteVoiceDetector`` for one transcript's chunks."""
    return RemoteVoiceDetector(endpoint, headers, post=post, timeout_s=timeout_s)


def _is_rule(value: Any) -> bool:
    return isinstance(value, str) and _RULE.fullmatch(value) is not None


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
    if not _is_rule(body.get("rule")):
        raise VoiceDetectionError(
            url, chunk, f"rule is {body.get('rule')!r}, not 16 hex digits"
        )
    return VoiceHeard(
        heard=heard,
        voiced_s=float(body["voiced_s"]),
        clear_s=float(body["clear_s"]),
        event_share=float(body["event_share"]),
    )
