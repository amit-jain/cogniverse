"""The page and text profiles a document search reads come from the tenant's
document defaults, narrowed to the schemas it has deployed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniverse_runtime.agent_dispatcher import document_search_target

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO = Path(__file__).resolve().parents[3]


def _shipped_backend() -> dict:
    return json.loads((REPO / "configs" / "config.json").read_text())["backend"]


def _backend(default: dict | None) -> dict:
    backend = _shipped_backend()
    backend["default_profiles"] = dict(backend["default_profiles"])
    if default is None:
        del backend["default_profiles"]["document"]
    else:
        backend["default_profiles"]["document"] = default
    return backend


def test_the_shipped_defaults_search_page_bands_and_text_pieces():
    assert document_search_target(_shipped_backend(), lambda schema: True) == {
        "visual_profile": "document_pplx_page_mv",
        "text_profile": "document_text_embeddinggemma2_sv",
        "deployed_document_schemas": (
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        ),
    }


@pytest.mark.parametrize(
    ("deployed", "schemas"),
    [
        ({"document_text_embeddinggemma2_sv"}, ("document_text_embeddinggemma2_sv",)),
        ({"document_text"}, ()),
        ({"document_pplx_page_mv"}, ("document_pplx_page_mv",)),
        ({"document_embeddinggemma2_sv"}, ()),
        ({"document_visual"}, ()),
        (set(), ()),
    ],
)
def test_only_the_default_profiles_schemas_the_tenant_deployed_are_searched(
    deployed, schemas
):
    """A tenant holding pages or text only under another profile's schema has
    nothing to search until its content is indexed under the default."""
    target = document_search_target(_shipped_backend(), deployed.__contains__)

    assert target == {
        "visual_profile": "document_pplx_page_mv",
        "text_profile": "document_text_embeddinggemma2_sv",
        "deployed_document_schemas": schemas,
    }


def test_a_tenants_own_document_defaults_are_followed():
    target = document_search_target(
        _backend(
            {"profile": "document_text_pplx", "beside": ["document_embeddinggemma2_sv"]}
        ),
        lambda schema: True,
    )

    assert target == {
        "visual_profile": "document_embeddinggemma2_sv",
        "text_profile": "document_text_pplx",
        "deployed_document_schemas": (
            "document_embeddinggemma2_sv",
            "document_text_pplx",
        ),
    }


def test_a_text_only_default_searches_no_page_profile():
    assert document_search_target(
        _backend({"profile": "document_text_semantic"}), lambda schema: True
    ) == {
        "visual_profile": None,
        "text_profile": "document_text_semantic",
        "deployed_document_schemas": ("document_text",),
    }


def test_no_document_default_searches_nothing():
    assert document_search_target(_backend(None), lambda schema: True) == {
        "visual_profile": None,
        "text_profile": None,
        "deployed_document_schemas": (),
    }


@pytest.mark.parametrize(
    ("default", "message"),
    [
        (
            {
                "profile": "document_text_semantic",
                "beside": ["document_text_pplx"],
            },
            "backend.default_profiles.document names two text profiles "
            "('document_text_semantic', 'document_text_pplx'); a document "
            "search reads one page profile and one text profile",
        ),
        (
            {
                "profile": "document_embeddinggemma2_sv",
                "beside": ["document_pplx_page_mv"],
            },
            "backend.default_profiles.document names two page profiles "
            "('document_embeddinggemma2_sv', 'document_pplx_page_mv'); a "
            "document search reads one page profile and one text profile",
        ),
        (
            {"profile": "document_missing"},
            "backend.default_profiles.document names 'document_missing', which "
            "is not a document profile in backend.profiles",
        ),
        (
            {"profile": "image_embeddinggemma2_sv"},
            "backend.default_profiles.document names 'image_embeddinggemma2_sv', "
            "which is not a document profile in backend.profiles",
        ),
    ],
)
def test_defaults_a_document_search_cannot_read_are_refused(default, message):
    with pytest.raises(ValueError) as refused:
        document_search_target(_backend(default), lambda schema: True)

    assert str(refused.value) == message


def test_a_schema_lookup_failure_is_not_read_as_undeployed():
    def lookup(schema: str) -> bool:
        raise ConnectionError("vespa config server refused")

    with pytest.raises(ConnectionError) as failure:
        document_search_target(_shipped_backend(), lookup)

    assert str(failure.value) == "vespa config server refused"
