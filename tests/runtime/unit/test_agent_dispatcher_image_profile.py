"""The dispatcher searches the tenant's deployed photo profile through its own
schema: the only one deployed, else the configured default among several."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniverse_runtime.agent_dispatcher import image_search_target
from tests.fixtures.colpali_opt_in import COLPALI_PROFILES

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

SHIPPED = json.loads(Path("configs/config.json").read_text())["backend"]
GEMMA_TARGET = {
    "image_profile": "image_embeddinggemma2_sv",
    "image_schema": "image_embeddinggemma2_sv",
}
# A tenant's second photo profile, beside the shipped default.
OTHER = "image_other_sv"
OTHER_TARGET = {"image_profile": OTHER, "image_schema": OTHER}
TWO_PHOTO_PROFILES = {
    **SHIPPED,
    "profiles": {
        name: profile
        for name, profile in SHIPPED["profiles"].items()
        if name not in COLPALI_PROFILES
    }
    | {
        OTHER: {
            **SHIPPED["profiles"]["image_embeddinggemma2_sv"],
            "schema_name": OTHER,
        }
    },
}


def _deployed(*schemas: str):
    return lambda schema: schema in schemas


def test_both_deployed_searches_the_shipped_default_gemma2_profile():
    target = image_search_target(
        TWO_PHOTO_PROFILES, _deployed(OTHER, "image_embeddinggemma2_sv")
    )

    assert target == GEMMA_TARGET


def test_a_tenant_defaulting_to_another_photo_profile_searches_it():
    backend = {
        **TWO_PHOTO_PROFILES,
        "default_profiles": {"image": {"profile": OTHER}},
    }

    target = image_search_target(backend, _deployed(OTHER, "image_embeddinggemma2_sv"))

    assert target == OTHER_TARGET


def test_a_tenant_with_only_another_photo_schema_searches_it_despite_the_default():
    assert image_search_target(TWO_PHOTO_PROFILES, _deployed(OTHER)) == OTHER_TARGET


@pytest.mark.colpali
@pytest.mark.parametrize(
    ("default", "deployed"),
    [
        (SHIPPED["default_profiles"], ("image_colpali_mv",)),
        (
            {"image": {"profile": "image_colpali_mv"}},
            ("image_colpali_mv", "image_embeddinggemma2_sv"),
        ),
    ],
    ids=["only-colpali-deployed", "defaulting-to-colpali"],
)
def test_a_tenant_whose_photos_are_on_colpali_searches_it(default, deployed):
    backend = {**SHIPPED, "default_profiles": default}

    assert image_search_target(backend, _deployed(*deployed)) == {
        "image_profile": "image_colpali_mv",
        "image_schema": "image_colpali_mv",
    }


def test_a_tenant_with_only_the_gemma2_schema_searches_it():
    assert image_search_target(SHIPPED, _deployed("image_embeddinggemma2_sv")) == (
        GEMMA_TARGET
    )


def test_a_tenant_with_no_photo_schema_has_no_target():
    assert (
        image_search_target(SHIPPED, _deployed("video_embeddinggemma2_sv_chunk_30s"))
        is None
    )


def test_two_deployed_photo_profiles_and_no_default_are_refused():
    backend = {**TWO_PHOTO_PROFILES, "default_profiles": {}}

    with pytest.raises(ValueError) as caught:
        image_search_target(backend, _deployed(OTHER, "image_embeddinggemma2_sv"))

    assert str(caught.value) == (
        "Multiple profiles available for type 'image' but no default configured. "
        "Available profiles: ['image_embeddinggemma2_sv', 'image_other_sv']. "
        "Either specify 'profile' in query_dict or configure "
        "backend.default_profiles.image.profile"
    )
