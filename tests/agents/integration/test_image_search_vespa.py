"""Real-Vespa execution coverage for ImageSearchAgent._search_vespa.

Deploys the ``image_colpali_mv`` schema, feeds two ColPali-style image docs
with known multi-vector embeddings, then runs the agent's real Vespa query and
asserts the matching image is retrieved and ranked first. Exercises the schema
name, the ``float_float`` rank profile, the ``query(qt)`` mapped-tensor format,
and the result parse end to end — the path the streaming test (which asserts
only ``results is list``) cannot reach because ``_search_vespa`` swallows a
non-200 into an empty list.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_agents.image_search_agent import ImageSearchAgent, ImageSearchDeps
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from tests.fixtures.shipped_config import shipped_profiles_config
from tests.utils.vespa_test_helpers import deploy_tenant_schema, schema_full_name

pytestmark = [
    pytest.mark.colpali,
    pytest.mark.integration,
    pytest.mark.requires_docker,
]

TENANT = "img_rt"
# A query token that aligns with the sunset doc and opposes the cat doc.
# The schema's visual embedding subspace is v[320], so the fed blocks and the
# query(qt) tensor must be 320-dim or the document/v1 feed 400s.
_MATCH = [0.5] * 320
_OPPOSED = [-0.5] * 320


@pytest.fixture(scope="module")
def image_schema(shared_vespa):
    full = deploy_tenant_schema(
        shared_vespa, tenant_id=TENANT, base_schema_name="image_colpali_mv"
    )
    http_port = shared_vespa["http_port"]

    docs = {
        "img_sunset": {
            "image_id": "img_sunset",
            "image_title": "Sunset over mountains",
            "source_url": "s3://corpus/images/sunset.jpg",
            "image_description": "a warm sunset",
            "embedding": {"blocks": {"0": _MATCH}},
        },
        "img_cat": {
            "image_id": "img_cat",
            "image_title": "Cat on a table",
            "source_url": "s3://corpus/images/cat.jpg",
            "image_description": "a grey cat",
            "embedding": {"blocks": {"0": _OPPOSED}},
        },
    }
    for doc_id, fields in docs.items():
        r = requests.post(
            f"http://localhost:{http_port}/document/v1/image/{full}/docid/{doc_id}",
            json={"fields": fields},
            timeout=15,
        )
        assert r.status_code in (200, 201), r.text[:300]

    time.sleep(2)
    yield {"full": full, "http_port": http_port}

    for doc_id in docs:
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/image/{full}/docid/{doc_id}",
                timeout=5,
            )
        except requests.RequestException:
            pass


def _colpali_agent(vespa_endpoint: str) -> ImageSearchAgent:
    return ImageSearchAgent(
        deps=ImageSearchDeps(
            tenant_id=TENANT,
            vespa_endpoint=vespa_endpoint,
            image_profile="image_colpali_mv",
            image_schema="image_colpali_mv",
            encoder_config=shipped_profiles_config(),
            deployed_image_schema=True,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        )
    )


@pytest.fixture
def agent(image_schema):
    return _colpali_agent(f"http://localhost:{image_schema['http_port']}")


def test_schema_name_matches_agent_query_target(image_schema):
    # The agent builds image_colpali_mv_<canonical_tenant> — deploy must
    # produce the same name or every query 404s.
    assert image_schema["full"] == schema_full_name("image_colpali_mv", TENANT)


@pytest.mark.asyncio
async def test_search_vespa_retrieves_and_ranks_matching_image(agent):
    query_embedding = np.array([_MATCH], dtype=np.float32)

    results = await agent._search_vespa(
        query_embedding=query_embedding,
        query_text="sunset over mountains",
        ranking="float_float",
        limit=5,
        filters=None,
    )

    assert results, "real Vespa image query returned no results"
    ids = [r.image_id for r in results]
    assert "img_sunset" in ids
    # The aligned image must outrank the opposed one.
    assert results[0].image_id == "img_sunset", ids
    assert ids == ["img_sunset", "img_cat"]
    # max_sim of the fed 0.5-blocks against the 0.5-query token: 320 x 0.25.
    assert results[0].relevance_score == pytest.approx(80.0)
    assert results[1].relevance_score == pytest.approx(-80.0)

    sunset = next(r for r in results if r.image_id == "img_sunset")
    assert sunset.image_url == "s3://corpus/images/sunset.jpg"
    assert sunset.title == "Sunset over mountains"


@pytest.mark.asyncio
async def test_hybrid_search_adds_native_rank_to_visual_similarity(agent):
    # Hybrid must inject userQuery() so the text score sees the query terms;
    # without it every hit's nativeRank is 0.
    query_embedding = np.array([_MATCH], dtype=np.float32)

    results = await agent._search_vespa(
        query_embedding=query_embedding,
        query_text="sunset mountains",
        ranking="hybrid_float_bm25",
        limit=5,
        filters=None,
    )

    assert results, "hybrid image query returned no results"
    # hybrid_float_bm25 ranks by the MaxSim averaged over the query tokens
    # (one token here: 320 x 0.25 = 80 for the aligned image, -80 for the
    # opposed one) plus nativeRank(image_title, image_description). Both query
    # terms hit the sunset doc and neither hits the cat doc, so the cat doc
    # scores its visual similarity alone.
    assert [r.image_id for r in results] == ["img_sunset", "img_cat"]
    # nativeRank over the fixed two-document corpus is deterministic; the value
    # is the recorded text score of the sunset doc.
    assert results[0].relevance_score == pytest.approx(80.0 + 0.19511743249235)
    assert results[1].relevance_score == pytest.approx(-80.0)


@pytest.mark.asyncio
async def test_search_images_propagates_vespa_outage():
    # A Vespa outage must surface (500), not be swallowed into an empty 200.
    from types import SimpleNamespace

    a = _colpali_agent("http://127.0.0.1:1")  # closed port -> ConnectionError
    a._query_encoder = SimpleNamespace(
        encode=lambda q: np.zeros((1, 320), dtype=np.float32)
    )

    with pytest.raises(requests.RequestException):
        await a.search_images("cat", search_mode="semantic", limit=5)
