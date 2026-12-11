"""The voice detector client against the sound-embedding server over real HTTP.

No test loads a model on this host, so the server's own app runs with the
amplitude-keyed model doubles of ``tests/utils/voice_detector``: the request
decoding, the counting and the three-level rule are the server's, and every
expected number is worked out from the chunk's audio. The real models answer
recorded audio on the cluster's pod in
``tests/ingestion/integration/test_voice_detection_remote.py``. Answers the
server cannot give (not JSON, a level outside the three, a broken measure)
come from ``ScriptedVoiceDetector``.
"""

from __future__ import annotations

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
import requests
import torch
from cogniverse_cli.modal_inference.servers import clap as server

from cogniverse_core.common.models.voice_detection import (
    VOICE_DETECTION_TIMEOUT_S,
    VOICE_RULE_TIMEOUT_S,
    VoiceDetectionError,
    VoiceRuleError,
    remote_voice_detector,
    voice_detection_rule,
)
from cogniverse_core.common.models.whisper_transcription import (
    AudioChunk,
    VoiceHeard,
)
from cogniverse_core.ingestion.exceptions import is_transient_failure
from tests.utils.voice_detection_http import (
    SCRIPTED_RULE,
    ScriptedVoiceDetector,
    served,
)
from tests.utils.voice_detector import (
    DOUBLES_RULE,
    amplitude_detector,
    loaded_detector,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

RATE = 16000


@pytest.fixture(scope="module")
def sidecar_url():
    with served(server.build_app(server.ClapEmbedConfig())) as url:
        yield url


@pytest.fixture
def models():
    doubles = amplitude_detector()
    server._VOICE_MODELS = loaded_detector(doubles)
    yield doubles
    server._VOICE_MODELS = None


def _chunk(
    *segments: tuple[float, float], index: int = 0, start_s: float = 0.0
) -> AudioChunk:
    """A chunk of consecutive ``(seconds, amplitude)`` stretches."""
    samples = np.concatenate(
        [
            np.full(round(seconds * RATE), round(amplitude * 32767), dtype=np.int16)
            for seconds, amplitude in segments
        ]
    )
    return AudioChunk(index, round(start_s * RATE), samples)


# The same audio and numbers the server's own tests pin
# (tests/core/unit/test_voice_detection_server.py).
LEVELS = [
    # 3 s loud enough for the VAD's clear level: 93.75 windows, so 94.
    ([(3.0, 0.9), (7.0, 0.0)], VoiceHeard("speech", 3.008, 3.008, 0.0)),
    # 1 s the VAD hears as voiced, not clear: 31.25 windows, so 32.
    ([(1.0, 0.6), (9.0, 0.0)], VoiceHeard("voice", 1.024, 0.0, 0.0)),
    # The VAD hears nothing; the event model hears speech in 600 of the
    # 10 s chunk's frames.
    ([(6.0, 0.3), (4.0, 0.0)], VoiceHeard("voice", 0.0, 0.0, 0.6)),
    ([(10.0, 0.0)], VoiceHeard("none", 0.0, 0.0, 0.0)),
]


@pytest.mark.parametrize(("segments", "expected"), LEVELS)
def test_a_chunk_comes_back_with_the_servers_level_and_measures(
    sidecar_url, models, segments, expected
):
    detect_voice = remote_voice_detector(sidecar_url, {})

    assert detect_voice(_chunk(*segments)) == expected
    # The server decoded the chunk's own samples: one request, 10 s of them.
    assert models.vad.calls == [(torch.float32, (160000,), RATE)]
    assert models.features.calls == [(np.dtype("int16"), (160000,))]


def test_an_empty_chunk_is_no_voice_without_reaching_the_models(sidecar_url, models):
    detect_voice = remote_voice_detector(sidecar_url, {})

    heard = detect_voice(AudioChunk(0, 0, np.zeros(0, dtype=np.int16)))

    assert heard == VoiceHeard("none", 0.0, 0.0, 0.0)
    assert (models.vad.calls, models.features.calls) == ([], [])


def test_concurrent_chunks_through_one_detector_each_get_their_own_answer(
    sidecar_url, models
):
    detect_voice = remote_voice_detector(sidecar_url, {})
    cases = [
        (_chunk(*segments, index=i), expected)
        for i, (segments, expected) in enumerate(LEVELS)
    ] * 4
    barrier = Barrier(len(cases))

    def ask(chunk: AudioChunk) -> VoiceHeard:
        barrier.wait(timeout=30)
        return detect_voice(chunk)

    with ThreadPoolExecutor(len(cases)) as pool:
        answers = list(pool.map(ask, [chunk for chunk, _ in cases]))

    assert answers == [expected for _, expected in cases]
    assert len(models.vad.calls) == 16


def test_the_request_goes_to_detect_voice_with_the_given_headers_and_timeout():
    sent = []

    class Answer:
        status_code = 200
        text = ""

        def json(self):
            return {
                "heard": "voice",
                "voiced_s": 1,
                "clear_s": 0.5,
                "event_share": 0.25,
                "rule": "0123456789abcdef",
            }

    def post(url, **kwargs):
        sent.append((url, sorted(kwargs), kwargs["headers"], kwargs["timeout"]))
        return Answer()

    headers = {"Authorization": "Bearer key-1"}
    detect_voice = remote_voice_detector("http://sound:8000/", headers, post=post)
    heard = detect_voice(_chunk((1.0, 0.5)))

    assert heard == VoiceHeard("voice", 1.0, 0.5, 0.25)
    assert detect_voice.rules == {"0123456789abcdef"}
    assert sent == [
        (
            "http://sound:8000/detect/voice",
            ["headers", "json", "timeout"],
            {"Authorization": "Bearer key-1"},
            VOICE_DETECTION_TIMEOUT_S,
        )
    ]
    assert VOICE_DETECTION_TIMEOUT_S == 60.0


def test_the_servers_decoder_reads_the_chunk_and_the_headers_arrive():
    chunk = _chunk((0.5, 0.25), (0.5, -0.5))
    with ScriptedVoiceDetector(lambda samples: "voice") as detector:
        heard = remote_voice_detector(detector.url, {"Authorization": "Bearer key-1"})(
            chunk
        )
        session = requests.Session()
        session.headers["Authorization"] = "Bearer key-2"
        remote_voice_detector(detector.url, {}, post=session.post)(chunk)

    assert heard == VoiceHeard("voice", 1.12, 1.088, 0.585)
    assert detector.requests == [
        (chunk.samples.tobytes(), "Bearer key-1"),
        (chunk.samples.tobytes(), "Bearer key-2"),
    ]


def _refusal(caught, url: str, chunk: AudioChunk) -> str:
    """The reason of a ``VoiceDetectionError`` naming ``url`` and ``chunk``."""
    error = caught.value
    assert (error.url, error.chunk_index, error.start_s, error.end_s) == (
        f"{url}/detect/voice",
        chunk.index,
        chunk.start_s,
        chunk.end_s,
    )
    assert str(error) == (
        f"voice detection at {url}/detect/voice gave no answer for chunk "
        f"{chunk.index} ({chunk.start_s:.2f}-{chunk.end_s:.2f}s): {error.reason}"
    )
    return error.reason


def test_audio_the_server_refuses_raises_with_its_answer(sidecar_url, models):
    chunk = _chunk((31.0, 0.9), index=3, start_s=90.0)

    with pytest.raises(VoiceDetectionError) as caught:
        remote_voice_detector(sidecar_url, {})(chunk)

    assert _refusal(caught, sidecar_url, chunk) == (
        'HTTP 400: {"detail":"voice detection takes at most 30 s of audio, '
        'got 31.00 s"}'
    )
    assert str(caught.value) == (
        f"voice detection at {sidecar_url}/detect/voice gave no answer for chunk "
        '3 (90.00-121.00s): HTTP 400: {"detail":"voice detection takes at most '
        '30 s of audio, got 31.00 s"}'
    )
    assert models.vad.calls == []
    # A refusal is the same on every attempt.
    assert type(caught.value.__cause__) is requests.HTTPError
    assert caught.value.__cause__.response.status_code == 400
    assert is_transient_failure(caught.value) is False


def test_a_model_failing_on_the_server_raises_and_the_next_chunk_is_answered(
    sidecar_url, models
):
    class Failing:
        def audio_forward(self, audio, sr):
            raise RuntimeError("no kernel for this window")

    chunk = _chunk((3.0, 0.9), (7.0, 0.0), index=1, start_s=29.5)
    detect_voice = remote_voice_detector(sidecar_url, {})
    server._VOICE_MODELS = (Failing(), *loaded_detector(models)[1:])

    with pytest.raises(VoiceDetectionError) as caught:
        detect_voice(chunk)

    assert _refusal(caught, sidecar_url, chunk) == (
        'HTTP 500: {"detail":"clap_embed: voice detector inference failed '
        '(RuntimeError): no kernel for this window"}'
    )
    assert caught.value.__cause__.response.status_code == 500
    assert is_transient_failure(caught.value) is True
    server._VOICE_MODELS = loaded_detector(models)
    assert detect_voice(chunk) == VoiceHeard("speech", 3.008, 3.008, 0.0)


def test_a_detector_that_is_not_listening_raises():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed:
        closed.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{closed.getsockname()[1]}"
    chunk = _chunk((1.0, 0.9))

    with pytest.raises(VoiceDetectionError) as caught:
        remote_voice_detector(url, {})(chunk)

    assert type(caught.value.__cause__) is requests.ConnectionError
    assert _refusal(caught, url, chunk) == (
        f"ConnectionError: {caught.value.__cause__}"
    )
    assert is_transient_failure(caught.value) is True


def test_a_detector_slower_than_its_timeout_raises_at_the_timeout():
    chunk = _chunk((1.0, 0.9))
    with ScriptedVoiceDetector() as detector:
        detector.delay_s = 3.0
        started = time.monotonic()
        with pytest.raises(VoiceDetectionError) as caught:
            remote_voice_detector(detector.url, {}, timeout_s=0.3)(chunk)
        waited = time.monotonic() - started

        assert type(caught.value.__cause__) is requests.ReadTimeout
        assert _refusal(caught, detector.url, chunk) == (
            f"ReadTimeout: {caught.value.__cause__}"
        )
        assert 0.3 <= waited < 1.5
        assert is_transient_failure(caught.value) is True
        # The chunk reached the detector; only its answer came too late.
        assert detector.requests == [(chunk.samples.tobytes(), None)]


def test_a_failing_detector_raises_with_its_status_and_body():
    chunk = _chunk((1.0, 0.9))
    with ScriptedVoiceDetector() as detector:
        detector.fail_status = 503
        with pytest.raises(VoiceDetectionError) as caught:
            remote_voice_detector(detector.url, {})(chunk)

        assert _refusal(caught, detector.url, chunk) == (
            'HTTP 503: {"detail":"detector failing"}'
        )
        assert type(caught.value.__cause__) is requests.HTTPError
        assert str(caught.value.__cause__) == (
            f"HTTP 503 for url: {detector.url}/detect/voice"
        )
        assert caught.value.__cause__.response.status_code == 503
        # An outage another attempt gets past: the job is retried.
        assert is_transient_failure(caught.value) is True


ANSWER = {
    "heard": "voice",
    "voiced_s": 1.12,
    "clear_s": 1.088,
    "event_share": 0.585,
    "rule": SCRIPTED_RULE,
}


def _without(name: str) -> dict:
    return {key: value for key, value in ANSWER.items() if key != name}


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"not json", "the answer is not JSON: 'not json'"),
        (b"[1, 2]", "the answer is not a JSON object: [1, 2]"),
        (
            json.dumps({**ANSWER, "heard": "maybe"}).encode(),
            "heard is 'maybe', not one of ['none', 'voice', 'speech']",
        ),
        (
            json.dumps(_without("heard")).encode(),
            "heard is None, not one of ['none', 'voice', 'speech']",
        ),
        (
            json.dumps({**ANSWER, "heard": ["voice"]}).encode(),
            "heard is ['voice'], not one of ['none', 'voice', 'speech']",
        ),
        (
            json.dumps(_without("voiced_s")).encode(),
            "voiced_s is None, not a number of at least 0",
        ),
        (
            json.dumps({**ANSWER, "clear_s": "1.0"}).encode(),
            "clear_s is '1.0', not a number of at least 0",
        ),
        (
            json.dumps({**ANSWER, "clear_s": True}).encode(),
            "clear_s is True, not a number of at least 0",
        ),
        (
            json.dumps({**ANSWER, "event_share": -0.1}).encode(),
            "event_share is -0.1, not a number of at least 0",
        ),
        (
            json.dumps({**ANSWER, "event_share": float("nan")}).encode(),
            "event_share is nan, not a number of at least 0",
        ),
        (json.dumps(_without("rule")).encode(), "rule is None, not 16 hex digits"),
        (
            json.dumps({**ANSWER, "rule": "5C0DE7EC7ED0A11E"}).encode(),
            "rule is '5C0DE7EC7ED0A11E', not 16 hex digits",
        ),
        (
            json.dumps({**ANSWER, "rule": SCRIPTED_RULE + "0"}).encode(),
            "rule is '5c0de7ec7ed0a11e0', not 16 hex digits",
        ),
        (
            json.dumps({**ANSWER, "rule": 5}).encode(),
            "rule is 5, not 16 hex digits",
        ),
    ],
)
def test_an_answer_that_is_not_a_level_with_its_measures_raises(raw, reason):
    chunk = _chunk((1.0, 0.9), index=2, start_s=58.7)
    with ScriptedVoiceDetector() as detector:
        detector.raw_answer = raw
        detect_voice = remote_voice_detector(detector.url, {})
        with pytest.raises(VoiceDetectionError) as caught:
            detect_voice(chunk)

        assert _refusal(caught, detector.url, chunk) == reason
        assert detect_voice.rules == set()
        # The detector answered; asking again gets the same answer.
        assert is_transient_failure(caught.value) is False


def test_the_scripted_detector_refuses_what_the_server_refuses(sidecar_url, models):
    """The double used by the callers' tests stays the server's contract:
    the same refused chunk gets the same answer from both."""
    chunk = _chunk((31.0, 0.9))
    with ScriptedVoiceDetector() as detector:
        reasons = []
        for url in (sidecar_url, detector.url):
            with pytest.raises(VoiceDetectionError) as caught:
                remote_voice_detector(url, {})(chunk)
            reasons.append(caught.value.reason)

        assert (
            reasons
            == [
                'HTTP 400: {"detail":"voice detection takes at most 30 s of audio, '
                'got 31.00 s"}'
            ]
            * 2
        )
        assert detector.requests == []


def test_the_detector_names_the_rule_its_answers_carry(sidecar_url, models):
    detect_voice = remote_voice_detector(sidecar_url, {})

    named = voice_detection_rule(sidecar_url, {})
    before = set(detect_voice.rules)
    detect_voice(_chunk((1.0, 0.6), (9.0, 0.0)))
    detect_voice(AudioChunk(1, 160000, np.zeros(0, dtype=np.int16)))

    assert (named, before, detect_voice.rules) == (DOUBLES_RULE, set(), {DOUBLES_RULE})


def test_the_rule_request_goes_to_the_rule_path_with_the_given_headers_and_timeout():
    sent = []

    class Answer:
        status_code = 200
        text = ""

        def json(self):
            return {"rule": "0123456789abcdef", "limits": {"NONE_MAX_VOICED_S": 0.1}}

    def get(url, **kwargs):
        sent.append((url, sorted(kwargs), kwargs["headers"], kwargs["timeout"]))
        return Answer()

    rule = voice_detection_rule(
        "http://sound:8000/", {"Authorization": "Bearer key-1"}, get=get
    )

    assert rule == "0123456789abcdef"
    assert sent == [
        (
            "http://sound:8000/detect/voice/rule",
            ["headers", "timeout"],
            {"Authorization": "Bearer key-1"},
            VOICE_RULE_TIMEOUT_S,
        )
    ]
    assert VOICE_RULE_TIMEOUT_S == 60.0


def test_the_rule_request_carries_its_headers_to_the_detector():
    with ScriptedVoiceDetector() as detector:
        detector.rule = "00000000000000aa"
        rule = voice_detection_rule(detector.url, {"Authorization": "Bearer key-1"})
        session = requests.Session()
        session.headers["Authorization"] = "Bearer key-2"
        voice_detection_rule(detector.url, {}, get=session.get)

    assert rule == "00000000000000aa"
    assert detector.rule_requests == ["Bearer key-1", "Bearer key-2"]
    assert detector.requests == []


def test_a_rule_that_changes_between_chunks_is_among_the_rules_heard():
    chunks = [_chunk((1.0, 0.9), index=i) for i in range(4)]
    with ScriptedVoiceDetector() as detector:
        detector.rule_after = {3: "00000000000000bb"}
        detect_voice = remote_voice_detector(detector.url, {})
        first = voice_detection_rule(detector.url, {})
        seen = []
        for chunk in chunks:
            detect_voice(chunk)
            seen.append(set(detect_voice.rules))
        last = voice_detection_rule(detector.url, {})

    assert (first, last) == (SCRIPTED_RULE, "00000000000000bb")
    assert seen == [
        {SCRIPTED_RULE},
        {SCRIPTED_RULE},
        {SCRIPTED_RULE, "00000000000000bb"},
        {SCRIPTED_RULE, "00000000000000bb"},
    ]


def test_concurrent_chunks_and_rule_requests_each_get_the_detectors_rule():
    chunks = [_chunk((1.0, 0.9), index=i) for i in range(8)]
    with ScriptedVoiceDetector() as detector:
        detector.delay_s = 0.05
        detect_voice = remote_voice_detector(detector.url, {})
        barrier = Barrier(16)

        def ask(i: int):
            barrier.wait(timeout=30)
            if i % 2:
                return voice_detection_rule(detector.url, {})
            return detect_voice(chunks[i // 2])

        with ThreadPoolExecutor(16) as pool:
            answers = list(pool.map(ask, range(16)))

    assert not barrier.broken
    assert answers == [VoiceHeard("speech", 3.168, 2.944, 0.5033), SCRIPTED_RULE] * 8
    assert detect_voice.rules == {SCRIPTED_RULE}
    assert len(detector.requests) == 8
    assert detector.rule_requests == [None] * 8


def _no_rule(caught, url: str) -> str:
    """The reason of a ``VoiceRuleError`` naming ``url``."""
    error = caught.value
    assert error.url == f"{url}/detect/voice/rule"
    assert str(error) == (
        f"the voice detector at {url}/detect/voice/rule named no rule: {error.reason}"
    )
    return error.reason


def test_a_detector_that_is_not_listening_names_no_rule():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed:
        closed.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{closed.getsockname()[1]}"

    with pytest.raises(VoiceRuleError) as caught:
        voice_detection_rule(url, {})

    assert type(caught.value.__cause__) is requests.ConnectionError
    assert _no_rule(caught, url) == f"ConnectionError: {caught.value.__cause__}"
    assert is_transient_failure(caught.value) is True


def test_a_rule_slower_than_its_timeout_raises_at_the_timeout():
    with ScriptedVoiceDetector() as detector:
        detector.rule_delay_s = 3.0
        started = time.monotonic()
        with pytest.raises(VoiceRuleError) as caught:
            voice_detection_rule(detector.url, {}, timeout_s=0.3)
        waited = time.monotonic() - started

        assert type(caught.value.__cause__) is requests.ReadTimeout
        assert _no_rule(caught, detector.url) == (
            f"ReadTimeout: {caught.value.__cause__}"
        )
        assert 0.3 <= waited < 1.5
        assert is_transient_failure(caught.value) is True
        assert detector.rule_requests == [None]


@pytest.mark.parametrize(("status", "transient"), [(503, True), (404, False)])
def test_a_detector_failing_the_rule_request_raises_with_its_status_and_body(
    status, transient
):
    with ScriptedVoiceDetector() as detector:
        detector.rule_fail_status = status
        with pytest.raises(VoiceRuleError) as caught:
            voice_detection_rule(detector.url, {})

        assert _no_rule(caught, detector.url) == (
            f'HTTP {status}: {{"detail":"detector failing"}}'
        )
        assert type(caught.value.__cause__) is requests.HTTPError
        assert str(caught.value.__cause__) == (
            f"HTTP {status} for url: {detector.url}/detect/voice/rule"
        )
        assert caught.value.__cause__.response.status_code == status
        assert is_transient_failure(caught.value) is transient


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"not json", "the answer is not JSON: 'not json'"),
        (b"[1, 2]", "rule is None, not 16 hex digits"),
        (b"{}", "rule is None, not 16 hex digits"),
        (b'{"rule": ""}', "rule is '', not 16 hex digits"),
        (
            b'{"rule": "0123456789abcdeg"}',
            "rule is '0123456789abcdeg', not 16 hex digits",
        ),
        (b'{"rule": 12}', "rule is 12, not 16 hex digits"),
    ],
)
def test_an_answer_that_is_not_a_rule_raises(raw, reason):
    with ScriptedVoiceDetector() as detector:
        detector.raw_rule_answer = raw
        with pytest.raises(VoiceRuleError) as caught:
            voice_detection_rule(detector.url, {})

        assert _no_rule(caught, detector.url) == reason
        assert is_transient_failure(caught.value) is False


def test_the_scripted_detector_names_its_rule_as_the_server_does(sidecar_url, models):
    """The double's rule answer has the server's fields."""
    with ScriptedVoiceDetector() as detector:
        bodies = [
            requests.get(f"{url}/detect/voice/rule", timeout=10).json()
            for url in (sidecar_url, detector.url)
        ]

    assert bodies == [
        {"rule": rule, "limits": {}, "libraries": {}, "event_model_sha256": {}}
        for rule in (DOUBLES_RULE, SCRIPTED_RULE)
    ]
