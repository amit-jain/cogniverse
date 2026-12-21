"""The encoder, vector widths and service each shipped video profile names."""

from __future__ import annotations

import pytest

from tests.utils.vespa_test_helpers import load_raw_schema_json, shipped_profile

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


LONG_CHUNK_PROFILE = shipped_profile(
    profile_type="video", embedding_type="single_vector", modalities=("video",)
)
SINGLE_VECTOR_PROFILE = shipped_profile(
    profile_type="video", embedding_type="single_vector", modalities=("video", "audio")
)
FRAME_PROFILE = shipped_profile(
    profile_type="video", embedding_type="multi_vector", extract_keyframes=True
)
CHUNK_PROFILE = shipped_profile(
    profile_type="video", embedding_type="multi_vector", process_type="video_chunks"
)


def _assert_each_names_its_schema(*profiles) -> None:
    for profile in profiles:
        schema = load_raw_schema_json(profile.schema_name)
        assert schema["name"] == profile.schema_name


def test_video_profiles_use_the_deployed_encoder_contract():
    assert (
        LONG_CHUNK_PROFILE.embedding_model,
        LONG_CHUNK_PROFILE.schema_config["embedding_dim"],
        LONG_CHUNK_PROFILE.schema_config["binary_dim"],
    ) == ("google/embeddinggemma-2", 768, 96)
    assert (
        SINGLE_VECTOR_PROFILE.embedding_model,
        SINGLE_VECTOR_PROFILE.schema_config["embedding_dim"],
        SINGLE_VECTOR_PROFILE.schema_config["binary_dim"],
    ) == ("google/embeddinggemma-2", 768, 96)
    _assert_each_names_its_schema(LONG_CHUNK_PROFILE, SINGLE_VECTOR_PROFILE)
    assert {
        profile.profile_name: profile.extra_config["inference_services"]["embedding"]
        for profile in (LONG_CHUNK_PROFILE, SINGLE_VECTOR_PROFILE)
    } == {
        "video_embeddinggemma2_sv_chunk_30s": "vllm_omni_embed",
        "video_embeddinggemma2_sv_chunk_6s": "vllm_omni_embed",
    }


@pytest.mark.colpali
def test_colpali_video_profiles_use_the_deployed_encoder_contract():
    assert (
        FRAME_PROFILE.embedding_model,
        FRAME_PROFILE.schema_config["embedding_dim"],
        FRAME_PROFILE.schema_config["binary_dim"],
    ) == ("TomoroAI/tomoro-colqwen3-embed-4b", 320, 40)
    assert (
        CHUNK_PROFILE.embedding_model,
        CHUNK_PROFILE.schema_config["embedding_dim"],
        CHUNK_PROFILE.schema_config["binary_dim"],
    ) == ("TomoroAI/tomoro-colqwen3-embed-4b", 320, 40)
    _assert_each_names_its_schema(FRAME_PROFILE, CHUNK_PROFILE)
    assert (CHUNK_PROFILE.profile_name, FRAME_PROFILE.profile_name) == (
        "video_colqwen_omni_mv_chunk_30s",
        "video_colpali_smol500_mv_frame",
    )
    assert {
        profile.profile_name: profile.extra_config["inference_services"]["embedding"]
        for profile in (FRAME_PROFILE, CHUNK_PROFILE)
    } == {
        "video_colqwen_omni_mv_chunk_30s": "vllm_colpali",
        "video_colpali_smol500_mv_frame": "vllm_colpali",
    }
