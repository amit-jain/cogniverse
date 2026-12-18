"""The served voice detector answers what its two models record.

``tests/fixtures/model_references/voice_detection.json`` holds, for four
stretches of two clips cut from the tracked sample videos, how many Silero VAD
windows are voiced and clear and how many FireRedVAD event frames carry speech
or singing, recorded from the libraries themselves by
``scripts/record_model_references.py`` inside the clap-embed image. The pod's
``POST /detect/voice`` must turn the same audio into the same counts and the
answer they give:

- six seconds of a person talking: ``speech``;
- the first two seconds of it: ``voice``, too little clear speech;
- an outdoor clip with no speech: ``none``;
- two seconds of that clip where only the event model hears a voice: ``voice``.

Every answer carries the rule the pod names at ``GET /detect/voice/rule``,
which is the one this checkout's limits and the image's pins work out to.
"""

from __future__ import annotations

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import soundfile
from cogniverse_cli.modal_inference.servers import clap
from cogniverse_cli.modal_inference.servers.clap import (
    EVENT_FRAME_S,
    VAD_WINDOW_S,
    VOICE_SAMPLE_RATE,
)

from cogniverse_core.common.models.voice_detection import voice_detection_rule
from cogniverse_core.common.models.whisper_transcription import wav_bytes
from tests.utils.model_references import (
    REFERENCES_DIR,
    load_voice_reference,
    voice_detector_pins,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_inference("clap_embed")]

TALK = "v_-D1gdv_gQyw_first_6s.flac"
OUTDOOR = "v_-6dz6tBH77I.flac"


def _pinned_rule() -> dict:
    """What ``GET /detect/voice/rule`` answers for this checkout's limits in
    the image its Dockerfile and requirements pin."""
    pins = voice_detector_pins()
    covered = {
        "limits": {name: float(getattr(clap, name)) for name in clap.VOICE_RULE_LIMITS},
        "libraries": {
            name: pins["library"][name] for name in clap.VOICE_RULE_LIBRARIES
        },
        "event_model_sha256": pins["event_model_sha256"],
    }
    digest = hashlib.sha256(
        json.dumps(covered, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"rule": digest[:16], **covered}


RULE = _pinned_rule()["rule"]
# (clip, first sample, one past the last sample) -> the pod's whole answer.
ANSWERS = {
    (TALK, 0, 96000): {
        "heard": "speech",
        "voiced_s": 3.168,
        "clear_s": 2.944,
        "event_share": 0.5033,
        "rule": RULE,
    },
    (TALK, 0, 32000): {
        "heard": "voice",
        "voiced_s": 1.12,
        "clear_s": 1.088,
        "event_share": 0.585,
        "rule": RULE,
    },
    (OUTDOOR, 0, 128917): {
        "heard": "none",
        "voiced_s": 0.0,
        "clear_s": 0.0,
        "event_share": 0.2594,
        "rule": RULE,
    },
    (OUTDOOR, 48000, 80000): {
        "heard": "voice",
        "voiced_s": 0.0,
        "clear_s": 0.0,
        "event_share": 0.695,
        "rule": RULE,
    },
}


def _chunk_b64(clip: str, start: int, end: int) -> str:
    samples, rate = soundfile.read(
        REFERENCES_DIR / "voice_detection" / clip, dtype="int16"
    )
    assert (rate, samples.ndim) == (VOICE_SAMPLE_RATE, 1), clip
    return base64.b64encode(wav_bytes(samples[start:end])).decode("ascii")


def _detect(base_url: str, audio_b64: str) -> httpx.Response:
    return httpx.post(
        f"{base_url.rstrip('/')}/detect/voice",
        json={"audio_b64": audio_b64},
        timeout=120,
    )


def _answer(base_url: str, case: tuple[str, int, int]) -> dict:
    response = _detect(base_url, _chunk_b64(*case))
    assert response.status_code == 200, response.text
    return response.json()


def test_served_answers_match_the_recorded_reference(inference_endpoints):
    reference = load_voice_reference()
    base_url = inference_endpoints["clap_embed"].base_url

    assert [
        (case["clip"], case["start_sample"], case["end_sample"])
        for case in reference["cases"]
    ] == list(ANSWERS)
    for case in reference["cases"]:
        key = (case["clip"], case["start_sample"], case["end_sample"])
        seconds = (case["end_sample"] - case["start_sample"]) / VOICE_SAMPLE_RATE
        served = _answer(base_url, key)
        assert served == ANSWERS[key], key
        assert {
            "voiced_s": round(case["voiced_windows"] * VAD_WINDOW_S, 3),
            "clear_s": round(case["clear_windows"] * VAD_WINDOW_S, 3),
            "event_share": round(
                case["speech_or_singing_frames"] * EVENT_FRAME_S / seconds, 4
            ),
        } == {field: served[field] for field in ("voiced_s", "clear_s", "event_share")}


def test_the_pod_names_the_rule_this_checkout_and_its_image_pin(inference_endpoints):
    base_url = inference_endpoints["clap_embed"].base_url

    response = httpx.get(f"{base_url.rstrip('/')}/detect/voice/rule", timeout=120)

    assert (response.status_code, response.json()) == (200, _pinned_rule())
    assert voice_detection_rule(base_url, {}) == RULE


def test_an_answer_does_not_depend_on_the_audio_heard_before_it(inference_endpoints):
    base_url = inference_endpoints["clap_embed"].base_url
    order = [
        (OUTDOOR, 0, 128917),
        (TALK, 0, 96000),
        (OUTDOOR, 0, 128917),
        (OUTDOOR, 48000, 80000),
        (TALK, 0, 32000),
        (TALK, 0, 96000),
        (OUTDOOR, 48000, 80000),
    ]

    assert [_answer(base_url, case) for case in order] == [
        ANSWERS[case] for case in order
    ]


def test_concurrent_chunks_each_get_their_own_answer(inference_endpoints):
    base_url = inference_endpoints["clap_embed"].base_url
    cases = list(ANSWERS) * 4

    with ThreadPoolExecutor(max_workers=8) as pool:
        served = list(pool.map(lambda case: _answer(base_url, case), cases))

    assert served == [ANSWERS[case] for case in cases]


def test_audio_the_detector_does_not_take_is_refused_and_the_pod_keeps_answering(
    inference_endpoints,
):
    base_url = inference_endpoints["clap_embed"].base_url
    samples, _ = soundfile.read(
        REFERENCES_DIR / "voice_detection" / TALK, dtype="int16"
    )
    too_long = base64.b64encode(
        wav_bytes(samples.repeat(6)[: 31 * VOICE_SAMPLE_RATE])
    ).decode("ascii")

    refused = [
        _detect(base_url, "not base64!"),
        _detect(base_url, base64.b64encode(b"not audio").decode("ascii")),
        _detect(base_url, too_long),
    ]

    assert [(r.status_code, r.json()["detail"]) for r in refused] == [
        (400, "audio_b64 decode failed: Only base64 data is allowed"),
        (400, "audio decode failed: Format not recognised."),
        (400, "voice detection takes at most 30 s of audio, got 31.00 s"),
    ]
    assert _answer(base_url, (TALK, 0, 96000)) == ANSWERS[(TALK, 0, 96000)]
