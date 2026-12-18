"""Recorded reference outputs of the pinned models (tests/fixtures/model_references).

``scripts/record_model_references.py`` records them on CPU from each model's
reference library; tests compare what the cluster serves against them and
never load a model themselves.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from cogniverse_foundation.inference_specs import get_inference_service_spec

REFERENCES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "model_references"
CLAP_IMAGE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "clap_embed"
VOICE_LIBRARIES = (
    "silero-vad",
    "fireredvad",
    "kaldi-native-fbank",
    "kaldiio",
    "torch",
    "numpy",
)


def load_reference(name: str) -> dict:
    """The recording ``<name>.json``, checked against the pinned service spec."""
    payload = json.loads((REFERENCES_DIR / f"{name}.json").read_text(encoding="utf-8"))
    spec = get_inference_service_spec(payload["service"])
    if (payload["model"], payload["revision"]) != (spec.model_id, spec.model_revision):
        raise AssertionError(
            f"{name}.json records {payload['model']}@{payload['revision']} but "
            f"{spec.name} pins {spec.model_id}@{spec.model_revision}; re-record with "
            "scripts/record_model_references.py"
        )
    return payload


def voice_detector_pins() -> dict:
    """The voice detection libraries and event model the clap-embed image pins."""
    requirements = dict(
        line.split("==", 1)
        for line in (CLAP_IMAGE_DIR / "requirements.txt").read_text().splitlines()
        if "==" in line and not line.startswith("#")
    )
    checksums = dict(
        re.findall(
            r"^ARG VOICE_EVENT_(MODEL|CMVN)_SHA256=(\S+)$",
            (CLAP_IMAGE_DIR / "Dockerfile").read_text(),
            re.M,
        )
    )
    return {
        "event_model_sha256": {
            "model.pth.tar": checksums["MODEL"],
            "cmvn.ark": checksums["CMVN"],
        },
        "library": {name: requirements[name] for name in VOICE_LIBRARIES},
    }


def load_voice_reference() -> dict:
    """``voice_detection.json``, checked against the clap-embed image's pins
    and the clips it was recorded from."""
    payload = json.loads(
        (REFERENCES_DIR / "voice_detection.json").read_text(encoding="utf-8")
    )
    recorded = {
        "event_model_sha256": payload["event_model_sha256"],
        "library": {
            name: installed.split("+")[0]
            for name, installed in payload["library"].items()
        },
    }
    pins = voice_detector_pins()
    if recorded != pins:
        raise AssertionError(
            f"voice_detection.json records {recorded} but the clap-embed image "
            f"pins {pins}; re-record with scripts/record_model_references.py"
        )
    for case in payload["cases"]:
        clip = REFERENCES_DIR / "voice_detection" / case["clip"]
        actual = hashlib.sha256(clip.read_bytes()).hexdigest()
        if actual != case["clip_sha256"]:
            raise AssertionError(
                f"voice_detection.json records {case['clip']} as "
                f"{case['clip_sha256']} but the file is {actual}; re-record with "
                "scripts/record_model_references.py"
            )
    return payload


def reference_embedding(payload: dict, text: str, is_query: bool) -> np.ndarray:
    for case in payload["cases"]:
        if case["text"] == text and case["is_query"] == is_query:
            return np.asarray(case["embedding"], dtype=np.float32)
    raise KeyError(f"no recorded case for {text!r} (is_query={is_query})")


def reference_media_embedding(payload: dict, media: str) -> tuple[dict, np.ndarray]:
    """The recorded ``media`` document case and its vector."""
    for case in payload.get("media_cases", []):
        if case["media"] == media:
            return case, np.asarray(case["embedding"], dtype=np.float32)
    raise KeyError(f"no recorded {media} document case")
