"""Unit tests for the sound-embedding sidecar's ``POST /detect/voice``.

No test loads a model on this host, so the two detector models are stood in
by amplitude-keyed doubles with the real models' call surface: a request's
audio decides what each one answers and every expected number is worked out
from the audio alone. The decode, the counting, the three-level rule, the
locking and the error answers run for real. The real models are pinned on
recorded audio against the cluster's pod in
``tests/ingestion/integration/test_voice_detection_remote.py``.
"""

import base64
import hashlib
import importlib.metadata
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
import torch
from cogniverse_cli.modal_inference.servers import clap as server
from fastapi.testclient import TestClient

from tests.utils.voice_detector import (
    DOUBLES_RULE,
    LOAD_EVENTS,
    amplitude_detector,
    detector_packages,
    loaded_detector,
    rule_libraries,
    wav_b64,
    write_checkpoint,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture
def detector():
    models = amplitude_detector()
    server._VOICE_MODELS = loaded_detector(models)
    yield models
    server._VOICE_MODELS = None


@pytest.fixture
def client(detector):
    return TestClient(server.app)


def _detect(client, audio_b64: str):
    return client.post("/detect/voice", json={"audio_b64": audio_b64})


@pytest.mark.parametrize(
    "segments, expected",
    [
        # 3 s loud enough for the VAD's clear level: 93.75 windows, so 94.
        (
            [(3.0, 0.9), (7.0, 0.0)],
            {
                "heard": "speech",
                "voiced_s": 3.008,
                "clear_s": 3.008,
                "event_share": 0.0,
                "rule": DOUBLES_RULE,
            },
        ),
        # 1 s the VAD hears as voiced, not clear: 31.25 windows, so 32.
        (
            [(1.0, 0.6), (9.0, 0.0)],
            {
                "heard": "voice",
                "voiced_s": 1.024,
                "clear_s": 0.0,
                "event_share": 0.0,
                "rule": DOUBLES_RULE,
            },
        ),
        # The VAD hears nothing; the event model hears speech in 600 of the
        # 10 s chunk's frames.
        (
            [(6.0, 0.3), (4.0, 0.0)],
            {
                "heard": "voice",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.6,
                "rule": DOUBLES_RULE,
            },
        ),
        # Singing counts as speech does.
        (
            [(6.0, 0.1), (4.0, 0.0)],
            {
                "heard": "voice",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.6,
                "rule": DOUBLES_RULE,
            },
        ),
        # Music does not count.
        (
            [(6.0, 0.2), (4.0, 0.0)],
            {
                "heard": "none",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.0,
                "rule": DOUBLES_RULE,
            },
        ),
        # Speech frames in 35% of the chunk are still no voice.
        (
            [(3.5, 0.3), (6.5, 0.0)],
            {
                "heard": "none",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.35,
                "rule": DOUBLES_RULE,
            },
        ),
        # One more hundredth of the chunk is a voice.
        (
            [(3.6, 0.3), (6.4, 0.0)],
            {
                "heard": "voice",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.36,
                "rule": DOUBLES_RULE,
            },
        ),
        (
            [(10.0, 0.0)],
            {
                "heard": "none",
                "voiced_s": 0.0,
                "clear_s": 0.0,
                "event_share": 0.0,
                "rule": DOUBLES_RULE,
            },
        ),
    ],
)
def test_a_chunk_is_heard_from_its_voiced_time_and_event_share(
    client, segments, expected
):
    resp = _detect(client, wav_b64(*segments))

    assert (resp.status_code, resp.json()) == (200, expected)


@pytest.mark.parametrize(
    "voiced_windows, clear_windows, expected",
    [
        (4, 0, ("none", 0.128, 0.0)),
        (5, 0, ("voice", 0.16, 0.0)),
        (62, 62, ("voice", 1.984, 1.984)),
        (63, 63, ("speech", 2.016, 2.016)),
        (900, 62, ("voice", 28.8, 1.984)),
    ],
)
def test_the_levels_turn_at_their_window_counts(
    voiced_windows, clear_windows, expected
):
    windows = np.zeros(938, dtype=np.float32)
    windows[:voiced_windows] = 0.5
    windows[:clear_windows] = 0.8
    events = np.zeros((2998, 3), dtype=np.float32)

    heard = server.classify_voice(windows, events, 30.0, "0123456789abcdef")

    assert (heard.heard, heard.voiced_s, heard.clear_s) == expected
    assert (heard.event_share, heard.rule) == (0.0, "0123456789abcdef")


@pytest.mark.parametrize(
    "speech_frames, singing_frames, expected",
    [
        (1050, 0, ("none", 0.35)),
        (1051, 0, ("voice", 0.3503)),
        (0, 1051, ("voice", 0.3503)),
        # Overlapping speech and singing frames count once.
        (1000, 1000, ("none", 0.3333)),
    ],
)
def test_event_share_counts_speech_or_singing_frames(
    speech_frames, singing_frames, expected
):
    events = np.zeros((2998, 3), dtype=np.float32)
    events[:speech_frames, 0] = 0.9
    events[:singing_frames, 1] = 0.9
    events[:, 2] = 0.9

    heard = server.classify_voice(
        np.zeros(938, dtype=np.float32), events, 30.0, DOUBLES_RULE
    )

    assert (heard.heard, heard.event_share) == expected


def test_event_frames_are_smoothed_before_they_are_counted():
    """Each track is averaged over five frames, then speech counts from 0.4
    and singing from 0.5: one or two adjacent frames at 0.9 average at most
    0.36, three average 0.54 in the three frames holding all of them; three
    at 0.8 average 0.48, which is speech and not singing."""

    def share(track: int, frames: int, probability: float) -> float:
        events = np.zeros((1000, 3), dtype=np.float32)
        events[100 : 100 + frames, track] = probability
        return server.classify_voice(
            np.zeros(313, dtype=np.float32), events, 10.0, DOUBLES_RULE
        ).event_share

    speech, singing = 0, 1
    assert [
        share(speech, 1, 0.9),
        share(speech, 2, 0.9),
        share(speech, 3, 0.9),
        share(speech, 3, 0.8),
        share(singing, 3, 0.9),
        share(singing, 3, 0.8),
    ] == [0.0, 0.0, 0.003, 0.003, 0.003, 0.0]


def test_the_models_get_the_chunk_as_each_one_takes_it(client, detector):
    resp = _detect(client, wav_b64((2.0, 0.6), (1.0, 0.0)))

    assert resp.status_code == 200
    assert detector.vad.calls == [(torch.float32, (48000,), 16000)]
    assert detector.features.calls == [(np.dtype("int16"), (48000,))]
    assert detector.events.frames_seen == [298]


def test_audio_too_short_for_an_event_frame_is_judged_by_the_vad_alone(
    client, detector
):
    resp = _detect(client, wav_b64((0.02, 0.9)))

    assert (resp.status_code, resp.json()) == (
        200,
        {
            "heard": "none",
            "voiced_s": 0.032,
            "clear_s": 0.032,
            "event_share": 0.0,
            "rule": DOUBLES_RULE,
        },
    )
    assert detector.events.frames_seen == []


def test_audio_with_no_samples_is_no_voice_and_asks_no_model(client, detector):
    resp = _detect(client, wav_b64((0.0, 0.0)))

    assert (resp.status_code, resp.json()) == (
        200,
        {
            "heard": "none",
            "voiced_s": 0.0,
            "clear_s": 0.0,
            "event_share": 0.0,
            "rule": DOUBLES_RULE,
        },
    )
    assert (detector.vad.calls, detector.features.calls) == ([], [])


@pytest.mark.parametrize(
    "audio_b64, detail",
    [
        ("not-base64!!", "audio_b64 decode failed: Only base64 data is allowed"),
        (
            base64.b64encode(b"definitely not audio bytes").decode(),
            "audio decode failed: Format not recognised.",
        ),
        (
            wav_b64((1.0, 0.5), rate=48000),
            "voice detection takes 16000 Hz mono audio, got 48000 Hz with 1 channel",
        ),
        (
            wav_b64((1.0, 0.5), channels=2),
            "voice detection takes 16000 Hz mono audio, got 16000 Hz with 2 channels",
        ),
        (
            wav_b64((30.5, 0.5)),
            "voice detection takes at most 30 s of audio, got 30.50 s",
        ),
    ],
    ids=["not-base64", "not-audio", "48-khz", "stereo", "over-30-s"],
)
def test_audio_the_detector_cannot_take_is_refused_by_name(
    client, detector, audio_b64, detail
):
    resp = _detect(client, audio_b64)

    assert (resp.status_code, resp.json()) == (400, {"detail": detail})
    assert detector.vad.calls == []


def test_thirty_seconds_is_taken(client):
    resp = _detect(client, wav_b64((30.0, 0.6)))

    assert (resp.status_code, resp.json()) == (
        200,
        {
            "heard": "voice",
            "voiced_s": 30.016,
            "clear_s": 0.0,
            "event_share": 0.0,
            "rule": DOUBLES_RULE,
        },
    )


def test_concurrent_chunks_each_get_their_own_answer_one_at_a_time_in_the_vad(
    client, detector
):
    chunks = [
        wav_b64((seconds, amplitude), (10.0 - seconds, 0.0))
        for seconds, amplitude in [
            (3.0, 0.9),
            (1.0, 0.6),
            (6.0, 0.3),
            (6.0, 0.1),
            (3.5, 0.3),
            (2.5, 0.9),
            (0.1, 0.6),
            (8.0, 0.3),
        ]
    ]
    alone = [_detect(client, chunk).json() for chunk in chunks]
    detector.vad.most_in_flight = 0
    together = Barrier(len(chunks))

    def detect(chunk):
        together.wait(timeout=10)
        return _detect(client, chunk).json()

    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        answers = list(pool.map(detect, chunks))

    assert not together.broken
    assert answers == alone
    assert [answer["heard"] for answer in alone] == [
        "speech",
        "voice",
        "voice",
        "voice",
        "none",
        "speech",
        "none",
        "voice",
    ]
    assert detector.vad.most_in_flight == 1


def test_a_failing_model_is_an_error_that_names_it(client, detector):
    def broken(audio, sr):
        raise RuntimeError("window state corrupt")

    detector.vad.audio_forward = broken

    resp = _detect(client, wav_b64((1.0, 0.6)))

    assert (resp.status_code, resp.json()) == (
        500,
        {
            "detail": (
                "clap_embed: voice detector inference failed (RuntimeError): "
                "window state corrupt"
            )
        },
    )


@pytest.fixture
def unloaded():
    server._VOICE_MODELS = None
    yield
    server._VOICE_MODELS = None


def test_concurrent_first_requests_load_the_detector_once(
    monkeypatch, tmp_path, unloaded
):
    events: list = []
    Events, Features = detector_packages(monkeypatch, events)
    write_checkpoint(tmp_path)
    config = server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path))
    together = Barrier(12)

    def load():
        together.wait(timeout=10)
        return server._load_voice_models(config)

    with ThreadPoolExecutor(max_workers=12) as pool:
        loaded = list(pool.map(lambda _: load(), range(12)))

    assert not together.broken
    assert events == LOAD_EVENTS
    vad, features, event_model, rule = loaded[0]
    assert (vad, type(features), type(event_model)) == ("vad", Features, Events)
    assert features.cmvn_path == str(tmp_path / "cmvn.ark")
    assert rule == server.voice_rule(tmp_path)
    assert all(models is loaded[0] for models in loaded)


def test_a_missing_checkpoint_is_not_ready_and_the_next_request_retries(
    monkeypatch, tmp_path, unloaded
):
    events: list = []
    detector_packages(monkeypatch, events)
    app = server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    client = TestClient(app)

    failed = _detect(client, wav_b64((1.0, 0.6)))
    write_checkpoint(tmp_path)
    recovered = server._load_voice_models(
        server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path))
    )

    assert (failed.status_code, failed.json()) == (
        503,
        {
            "detail": (
                "clap_embed: voice detector load failed (FileNotFoundError): "
                f"[Errno 2] No such file or directory: '{tmp_path}/model.pth.tar'"
            )
        },
    )
    assert recovered[0] == "vad"


class _RunsOnLoad:
    """Pickles to a call that writes a file wherever it is unpickled."""

    def __init__(self, marker) -> None:
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_a_checkpoint_carrying_code_is_refused_without_running_it(
    monkeypatch, tmp_path, unloaded
):
    events: list = []
    detector_packages(monkeypatch, events)
    marker = tmp_path / "ran"
    write_checkpoint(tmp_path, payload=_RunsOnLoad(marker))
    client = TestClient(
        server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    )

    resp = _detect(client, wav_b64((1.0, 0.6)))

    assert resp.status_code == 503
    assert resp.json()["detail"].startswith(
        "clap_embed: voice detector load failed (UnpicklingError): Weights only load "
        "failed"
    )
    assert (marker.exists(), events, server._VOICE_MODELS) == (False, [], None)


@pytest.fixture
def clap_loaded():
    server._MODEL, server._PROCESSOR = object(), object()
    yield
    server._MODEL, server._PROCESSOR = None, None


def test_health_is_not_ready_until_the_voice_detector_loads(
    monkeypatch, tmp_path, unloaded, clap_loaded
):
    events: list = []
    detector_packages(monkeypatch, events)
    client = TestClient(
        server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    )

    failed = client.get("/health")
    write_checkpoint(tmp_path)
    recovered = client.get("/health")
    again = client.get("/health")

    assert (failed.status_code, failed.json()) == (
        503,
        {
            "detail": (
                "clap_embed: voice detector load failed (FileNotFoundError): "
                f"[Errno 2] No such file or directory: '{tmp_path}/model.pth.tar'"
            )
        },
    )
    ready = {
        "status": "ready",
        "model": "laion/clap-htsat-unfused",
        "model_revision": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
    }
    assert (recovered.status_code, recovered.json()) == (200, ready)
    assert (again.status_code, again.json()) == (200, ready)
    assert events == LOAD_EVENTS


LIMITS = {
    "VOICE_SAMPLE_RATE": 16000.0,
    "VOICE_MAX_SECONDS": 30.0,
    "VAD_WINDOW_S": 0.032,
    "VOICED_PROBABILITY": 0.5,
    "CLEAR_PROBABILITY": 0.8,
    "EVENT_FRAME_S": 0.01,
    "EVENT_SMOOTHING_FRAMES": 5.0,
    "EVENT_SPEECH_PROBABILITY": 0.4,
    "EVENT_SINGING_PROBABILITY": 0.5,
    "NONE_MAX_VOICED_S": 0.128,
    "NONE_MAX_EVENT_SHARE": 0.35,
    "SPEECH_MIN_CLEAR_S": 2.0,
}


def _event_model(model_dir, model: bytes = b"event model", cmvn: bytes = b"cmvn"):
    (model_dir / "model.pth.tar").write_bytes(model)
    (model_dir / "cmvn.ark").write_bytes(cmvn)


def test_the_rule_names_every_limit_library_and_event_model_file(monkeypatch, tmp_path):
    detector_packages(monkeypatch, [])
    _event_model(tmp_path)

    rule = server.voice_rule(tmp_path)

    covered = {
        "limits": LIMITS,
        "libraries": rule_libraries(),
        "event_model_sha256": {
            "model.pth.tar": hashlib.sha256(b"event model").hexdigest(),
            "cmvn.ark": hashlib.sha256(b"cmvn").hexdigest(),
        },
    }
    digest = hashlib.sha256(
        json.dumps(covered, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert rule.model_dump() == {"rule": digest[:16], **covered}
    assert sorted(rule_libraries()) == [
        "fireredvad",
        "kaldi-native-fbank",
        "silero-vad",
    ]
    assert server.voice_rule(tmp_path) == rule


def test_every_number_the_detector_answers_with_is_in_the_rule():
    numbers = {
        name
        for name, value in vars(server).items()
        if name.isupper()
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }

    # WINDOW_SECONDS is the embedding window, not the detector's.
    assert numbers - {"WINDOW_SECONDS"} == set(LIMITS)
    assert server.VOICE_RULE_LIMITS == tuple(LIMITS)


@pytest.mark.parametrize("limit", list(LIMITS))
def test_a_changed_limit_is_another_rule(monkeypatch, tmp_path, limit):
    detector_packages(monkeypatch, [])
    _event_model(tmp_path)
    shipped = server.voice_rule(tmp_path)

    monkeypatch.setattr(server, limit, getattr(server, limit) + 0.01)
    changed = server.voice_rule(tmp_path)

    assert changed.limits == {**LIMITS, limit: LIMITS[limit] + 0.01}
    assert changed.rule != shipped.rule
    assert (changed.libraries, changed.event_model_sha256) == (
        shipped.libraries,
        shipped.event_model_sha256,
    )


def test_a_changed_library_or_event_model_file_is_another_rule(monkeypatch, tmp_path):
    detector_packages(monkeypatch, [])
    _event_model(tmp_path)
    rules = [server.voice_rule(tmp_path).rule]

    for name in ("model.pth.tar", "cmvn.ark"):
        _event_model(tmp_path, **{name.split(".")[0]: b"retrained"})
        rules.append(server.voice_rule(tmp_path).rule)
        _event_model(tmp_path)
    for library in server.VOICE_RULE_LIBRARIES:
        pinned = rule_libraries()
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda name, library=library: "99.0" if name == library else pinned[name],
        )
        rules.append(server.voice_rule(tmp_path).rule)

    assert len(set(rules)) == 6


def test_the_rule_route_names_the_rule_every_answer_carries(
    monkeypatch, tmp_path, unloaded
):
    detector_packages(monkeypatch, [])
    write_checkpoint(tmp_path)
    client = TestClient(
        server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    )

    named = client.get("/detect/voice/rule")
    # No sample reaches a model, so the recorder models answer this chunk.
    answered = _detect(client, wav_b64((0.0, 0.0)))

    assert (named.status_code, named.json()) == (
        200,
        server.voice_rule(tmp_path).model_dump(),
    )
    assert (answered.status_code, answered.json()) == (
        200,
        {
            "heard": "none",
            "voiced_s": 0.0,
            "clear_s": 0.0,
            "event_share": 0.0,
            "rule": named.json()["rule"],
        },
    )


def test_the_rule_route_answers_the_loaded_rule(client, detector):
    resp = client.get("/detect/voice/rule")

    assert (resp.status_code, resp.json()) == (
        200,
        {
            "rule": DOUBLES_RULE,
            "limits": {},
            "libraries": {},
            "event_model_sha256": {},
        },
    )


def test_a_detector_that_cannot_load_names_no_rule(monkeypatch, tmp_path, unloaded):
    detector_packages(monkeypatch, [])
    client = TestClient(
        server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    )

    failed = client.get("/detect/voice/rule")
    empty = _detect(client, wav_b64((0.0, 0.0)))

    detail = {
        "detail": (
            "clap_embed: voice detector load failed (FileNotFoundError): "
            f"[Errno 2] No such file or directory: '{tmp_path}/model.pth.tar'"
        )
    }
    assert (failed.status_code, failed.json()) == (503, detail)
    # A chunk with no samples is not answered without a rule either.
    assert (empty.status_code, empty.json()) == (503, detail)


def test_concurrent_rule_requests_and_chunks_share_one_load(
    monkeypatch, tmp_path, unloaded
):
    events: list = []
    detector_packages(monkeypatch, events)
    write_checkpoint(tmp_path)
    client = TestClient(
        server.build_app(server.ClapEmbedConfig(voice_event_model_dir=str(tmp_path)))
    )
    together = Barrier(12)

    def ask(i):
        together.wait(timeout=10)
        if i % 2:
            return client.get("/detect/voice/rule").json()["rule"]
        return _detect(client, wav_b64((0.0, 0.0))).json()["rule"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        rules = list(pool.map(ask, range(12)))

    assert not together.broken
    assert rules == [server.voice_rule(tmp_path).rule] * 12
    assert events == LOAD_EVENTS
