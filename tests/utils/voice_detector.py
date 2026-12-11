"""Stand-ins for the voice detector's models, with the real models' call
surface, for tests of the sound-embedding sidecar's ``/detect/voice``.

Each double answers from the audio's amplitude, so a request's audio decides
what it is heard as: a stretch at 0.6 is voiced for the VAD, at 0.9 clear
speech; a stretch near 0.3 is speech for the event model, near 0.1 singing,
near 0.2 music.
"""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import io
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

RATE = 16000
# The rule the doubles answer under once ``loaded_detector`` holds them.
DOUBLES_RULE = "d0ab1e5d0ab1e5aa"


class AmplitudeVad:
    """Silero's surface: ``audio_forward(audio, sr)`` answers one probability
    per 512-sample window, here the window's peak amplitude. Counts how many
    calls are inside it at once."""

    def __init__(self) -> None:
        self.calls: list = []
        self.most_in_flight = 0
        self._in_flight = 0
        self._count = threading.Lock()

    def audio_forward(self, audio, sr):
        with self._count:
            self._in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self._in_flight)
        try:
            time.sleep(0.01)
            self.calls.append((audio.dtype, tuple(audio.shape), sr))
            padded = torch.nn.functional.pad(audio, (0, -len(audio) % 512))
            return padded.reshape(-1, 512).abs().max(dim=1).values.reshape(1, -1)
        finally:
            with self._count:
                self._in_flight -= 1


class AmplitudeFeatures:
    """AudioFeat's surface: ``extract(int16 samples)`` answers one feature row
    per 10 ms once 25 ms are in, here the frame's peak amplitude."""

    def __init__(self) -> None:
        self.calls: list = []

    def extract(self, samples):
        self.calls.append((samples.dtype, samples.shape))
        frames = 0 if len(samples) < 400 else 1 + (len(samples) - 400) // 160
        peaks = [
            float(np.abs(samples[i * 160 : i * 160 + 400]).max()) / 32768.0
            for i in range(frames)
        ]
        return (
            torch.tensor(peaks, dtype=torch.float32).reshape(frames, 1),
            len(samples) / RATE,
        )


class AmplitudeEvents:
    """DetectModel's surface: ``forward((1, frames, dim))`` answers
    ``((1, frames, 3), caches)`` with speech, singing and music per frame."""

    def __init__(self) -> None:
        self.frames_seen: list = []

    def forward(self, feat):
        peak = feat[0, :, 0]
        self.frames_seen.append(int(peak.shape[0]))

        def near(level):
            return ((peak > level - 0.04) & (peak < level + 0.04)).float() * 0.9

        return torch.stack([near(0.3), near(0.1), near(0.2)], dim=1).unsqueeze(0), []


def amplitude_detector() -> SimpleNamespace:
    """The three doubles, as ``vad``, ``features`` and ``events``."""
    return SimpleNamespace(
        vad=AmplitudeVad(), features=AmplitudeFeatures(), events=AmplitudeEvents()
    )


def rule_libraries() -> dict:
    """The versions the clap-embed image pins the rule's libraries at."""
    from cogniverse_cli.modal_inference.servers import clap

    from tests.utils.model_references import voice_detector_pins

    pins = voice_detector_pins()["library"]
    return {name: pins[name] for name in clap.VOICE_RULE_LIBRARIES}


def loaded_detector(models: SimpleNamespace, rule: str = DOUBLES_RULE) -> tuple:
    """What the server's loader holds once ``models`` answer under ``rule``."""
    from cogniverse_cli.modal_inference.servers import clap

    return (
        models.vad,
        models.features,
        models.events,
        clap.VoiceRuleResponse(
            rule=rule, limits={}, libraries={}, event_model_sha256={}
        ),
    )


def wav_bytes(*segments: tuple[float, float], rate: int = RATE, channels: int = 1):
    """PCM16 WAV of consecutive ``(seconds, amplitude)`` stretches."""
    pcm = np.concatenate(
        [
            np.full(round(seconds * rate), round(amplitude * 32767), dtype=np.int16)
            for seconds, amplitude in segments
        ]
    )
    if channels > 1:
        pcm = np.stack([pcm] * channels, axis=1)
    buf = io.BytesIO()
    sf.write(buf, pcm, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def wav_b64(*segments: tuple[float, float], rate: int = RATE, channels: int = 1):
    return base64.b64encode(wav_bytes(*segments, rate=rate, channels=channels)).decode()


def write_checkpoint(model_dir: Path, **extra) -> None:
    """An event-model checkpoint and CMVN file as the loader reads them."""
    torch.save(
        {
            "args": argparse.Namespace(idim=80, odim=3),
            "model_state_dict": {"out.weight": torch.ones(3, 2)},
            **extra,
        },
        model_dir / "model.pth.tar",
    )
    (model_dir / "cmvn.ark").write_bytes(b"cmvn")


LOAD_EVENTS = [
    ("events", 80, 3),
    ("state", ["out.weight"], True),
    ("eval",),
    ("features", "cmvn.ark"),
    ("vad",),
]


def detector_packages(monkeypatch, events: list):
    """Install the three model packages as recorders of what the loader asks
    of them, at the versions of ``rule_libraries()``; a load of
    ``write_checkpoint``'s files appends ``LOAD_EVENTS``. Returns the
    event-model and feature classes."""
    installed = importlib.metadata.version
    pinned = rule_libraries()
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: pinned[name] if name in pinned else installed(name),
    )

    class Events:
        def __init__(self, args):
            events.append(("events", args.idim, args.odim))

        def load_state_dict(self, state, strict):
            events.append(("state", sorted(state), strict))

        def eval(self):
            events.append(("eval",))

    class Features:
        def __init__(self, cmvn_path):
            events.append(("features", Path(cmvn_path).name))
            self.cmvn_path = cmvn_path

    def load_silero_vad():
        events.append(("vad",))
        return "vad"

    monkeypatch.setitem(
        sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=load_silero_vad)
    )
    monkeypatch.setitem(
        sys.modules,
        "fireredvad.core.detect_model",
        SimpleNamespace(DetectModel=Events),
    )
    monkeypatch.setitem(
        sys.modules, "fireredvad.core.audio_feat", SimpleNamespace(AudioFeat=Features)
    )
    return Events, Features
