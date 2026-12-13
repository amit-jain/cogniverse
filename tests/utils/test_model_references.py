"""The recorded model references stay pinned to the services' model identity."""

from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pytest

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.utils import model_references
from tests.utils.model_references import (
    load_reference,
    load_voice_reference,
    reference_embedding,
    reference_media_embedding,
    voice_detector_pins,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "service", "shapes"),
    [
        ("lateon", "colbert_pylate", [(True, 2, 128), (False, 2, 128)]),
        ("denseon", "denseon", [(False, 1, 768)]),
        ("embeddinggemma2", "vllm_omni_embed", [(True, 1, 768)] * 6),
        (
            "pplx_embed",
            "pplx_embed",
            [(True, 1, 1024)] * 2 + [(False, 1, 1024)] * 4,
        ),
    ],
)
def test_each_recording_matches_its_pinned_service(name, service, shapes):
    reference = load_reference(name)
    spec = get_inference_service_spec(service)

    assert (reference["service"], reference["model"], reference["revision"]) == (
        spec.name,
        spec.model_id,
        spec.model_revision,
    )
    assert reference["device"] == "cpu"
    assert reference["recorded_by"] == "scripts/record_model_references.py"
    assert [
        (
            case["is_query"],
            np.asarray(case["embedding"]).ndim,
            np.asarray(case["embedding"]).shape[-1],
        )
        for case in reference["cases"]
    ] == shapes


def test_a_recording_of_another_revision_is_refused(monkeypatch, tmp_path):
    payload = json.loads((model_references.REFERENCES_DIR / "lateon.json").read_text())
    payload["revision"] = "0" * 40
    (tmp_path / "lateon.json").write_text(json.dumps(payload))
    monkeypatch.setattr(model_references, "REFERENCES_DIR", tmp_path)

    with pytest.raises(AssertionError, match="re-record with"):
        load_reference("lateon")


def test_an_unrecorded_case_is_a_key_error():
    with pytest.raises(KeyError, match="no recorded case"):
        reference_embedding(load_reference("lateon"), "never recorded", True)


def test_the_omni_media_documents_are_one_audio_window_and_one_video_chunk():
    reference = load_reference("embeddinggemma2")
    cases = {
        media: reference_media_embedding(reference, media)
        for media in ("audio", "video")
    }

    assert {
        media: (case["source"], case["start"], case["end"], vector.shape)
        for media, (case, vector) in cases.items()
    } == {
        "audio": (
            "data/testset/evaluation/sample_videos/v_-IMXSEIabMM.mp4",
            0.0,
            10.0,
            (768,),
        ),
        "video": (
            "data/testset/evaluation/sample_videos/v_-IMXSEIabMM.mp4",
            0.0,
            6.0,
            (768,),
        ),
    }
    with pytest.raises(KeyError, match="no recorded image document case"):
        reference_media_embedding(reference, "image")


def test_the_voice_recording_matches_the_image_pins_and_its_clips():
    reference = load_voice_reference()
    pins = voice_detector_pins()

    assert {
        key: value
        for key, value in reference.items()
        if key not in ("cases", "library")
    } == {
        "service": "clap_embed",
        "event_model_sha256": pins["event_model_sha256"],
        "device": "cpu",
        "recorded_by": "scripts/record_model_references.py",
    }
    assert {
        name: installed.split("+")[0]
        for name, installed in reference["library"].items()
    } == pins["library"]
    assert [
        (case["clip"], case["start_sample"], case["end_sample"])
        for case in reference["cases"]
    ] == [
        ("v_-D1gdv_gQyw_first_6s.flac", 0, 96000),
        ("v_-D1gdv_gQyw_first_6s.flac", 0, 32000),
        ("v_-6dz6tBH77I.flac", 0, 128917),
        ("v_-6dz6tBH77I.flac", 48000, 80000),
    ]
    assert [sorted(case) for case in reference["cases"]] == [
        [
            "clear_windows",
            "clip",
            "clip_sha256",
            "end_sample",
            "event_frames",
            "speech_or_singing_frames",
            "start_sample",
            "vad_windows",
            "voiced_windows",
        ]
    ] * 4


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("library", "silero-vad"),
        ("library", "fireredvad"),
        ("library", "kaldi-native-fbank"),
        ("library", "kaldiio"),
        ("library", "torch"),
        ("library", "numpy"),
        ("event_model_sha256", "model.pth.tar"),
        ("event_model_sha256", "cmvn.ark"),
    ],
)
def test_a_voice_recording_of_other_pins_is_refused(
    monkeypatch, tmp_path, section, key
):
    source = model_references.REFERENCES_DIR / "voice_detection.json"
    payload = json.loads(source.read_text())
    shutil.copytree(source.parent / "voice_detection", tmp_path / "voice_detection")
    payload[section][key] = "0.0.0"
    (tmp_path / "voice_detection.json").write_text(json.dumps(payload))
    monkeypatch.setattr(model_references, "REFERENCES_DIR", tmp_path)

    with pytest.raises(AssertionError) as raised:
        load_voice_reference()

    recorded = {
        "event_model_sha256": payload["event_model_sha256"],
        "library": {
            name: installed.split("+")[0]
            for name, installed in payload["library"].items()
        },
    }
    assert recorded[section][key] == "0.0.0"
    assert str(raised.value) == (
        f"voice_detection.json records {recorded} but the clap-embed image "
        f"pins {voice_detector_pins()}; re-record with "
        "scripts/record_model_references.py"
    )


def test_a_voice_recording_of_another_clip_is_refused(monkeypatch, tmp_path):
    source = model_references.REFERENCES_DIR / "voice_detection.json"
    payload = json.loads(source.read_text())
    shutil.copytree(source.parent / "voice_detection", tmp_path / "voice_detection")
    shutil.copy(source, tmp_path / "voice_detection.json")
    changed = tmp_path / "voice_detection" / "v_-6dz6tBH77I.flac"
    changed.write_bytes(changed.read_bytes() + b"\0")
    monkeypatch.setattr(model_references, "REFERENCES_DIR", tmp_path)

    with pytest.raises(AssertionError) as raised:
        load_voice_reference()

    assert str(raised.value) == (
        "voice_detection.json records v_-6dz6tBH77I.flac as "
        f"{payload['cases'][2]['clip_sha256']} but the file is "
        f"{hashlib.sha256(changed.read_bytes()).hexdigest()}; re-record with "
        "scripts/record_model_references.py"
    )


def test_the_pplx_recording_holds_the_8bit_form_production_stores():
    from cogniverse_core.common.models.model_loaders import pplx_int8

    reference = load_reference("pplx_embed")

    assert (reference["prompt"], reference["pooling"]) == ("", "mean")
    assert [case["int8"] for case in reference["cases"]] == [
        pplx_int8(np.asarray(case["embedding"])).tolist() for case in reference["cases"]
    ]
