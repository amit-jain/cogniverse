"""The shipped config samples keyframes at 0.5 fps, not the old 1.0.

At 1.0 fps a 10-minute video yields ~600 keyframes, each of which becomes an
embedding, a VLM description call, and an object-store write — 5-10x the
pipeline cost of a lower rate. The default was deliberately lowered to 0.5 fps
(one keyframe every two seconds). This pins that value so it can't silently
drift back to 1.0.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fixtures.colpali_opt_in import COLPALI_PROFILES
from tests.fixtures.shipped_config import load_shipped_config

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "configs" / "config.json"


def _config() -> dict:
    return json.loads(CONFIG.read_text())


def test_top_level_pipeline_default_is_half_fps():
    cfg = _config()
    pipeline = cfg["pipeline_config"]
    assert set(pipeline) == {
        "extract_keyframes",
        "transcribe_audio",
        "generate_descriptions",
        "generate_embeddings",
        "keyframe_fps",
    }
    assert pipeline["keyframe_fps"] == 0.5


def _fps_sampling(config: dict) -> dict:
    """Each profile that samples keyframes at a fixed rate: its cache-key
    rate (pipeline_config.keyframe_fps) and its extraction rate
    (strategies.segmentation.params.fps, which FrameSegmentationStrategy hands
    KeyframeProcessor). The two must agree, or the cache key describes a
    different rate than what was extracted."""
    return {
        name: (
            profile["pipeline_config"]["keyframe_fps"],
            profile["strategies"]["segmentation"]["params"]["fps"],
        )
        for name, profile in config["backend"]["profiles"].items()
        if (profile.get("pipeline_config") or {}).get("keyframe_strategy") == "fps"
    }


def test_every_fps_sampling_profile_samples_at_half_fps():
    sampling = _fps_sampling(_config())
    assert set(sampling.values()) == {(0.5, 0.5)}
    assert set(sampling) - COLPALI_PROFILES == set()


@pytest.mark.colpali
def test_the_frame_profile_is_the_one_that_samples_at_half_fps():
    assert _fps_sampling(_config()) == {"video_colpali_smol500_mv_frame": (0.5, 0.5)}


def test_the_default_video_profile_extracts_no_keyframes():
    """The default embeds 30-second chunks; it pays for no keyframe pass."""
    cfg = _config()
    default = cfg["backend"]["default_profiles"]["video"]["profile"]
    assert (
        cfg["backend"]["profiles"][default]["pipeline_config"]["extract_keyframes"]
        is False
    )
    assert default not in _fps_sampling(cfg)


def test_example_config_matches_the_shipped_default():
    example = json.loads(
        (REPO_ROOT / "configs" / "examples" / "config.example.json").read_text()
    )
    assert example["pipeline_config"]["keyframe_fps"] == 0.5


def test_chart_config_matches_the_shipped_default():
    """The Helm chart ships its OWN config.json (mounted over
    /app/configs/config.json in the runtime and ingestor pods), so a default
    changed only in configs/config.json never reaches a chart deployment.
    Pin the chart copy to the same sampling values as the repo config."""
    chart = load_shipped_config(
        REPO_ROOT / "charts" / "cogniverse" / "files" / "config.json"
    )
    assert chart["pipeline_config"]["keyframe_fps"] == 0.5
    assert _fps_sampling(chart) == _fps_sampling(_config())
