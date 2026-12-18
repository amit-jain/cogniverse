"""The second pass on the served LateOn model.

The cluster's ``colbert_pylate`` service scores real sentences, so the order
asserted is the model's own judgement of which text answers the query.
"""

from __future__ import annotations

import socket

import numpy as np
import pytest

from cogniverse_agents.search.second_pass import (
    LateInteractionSecondPass,
    maxsim,
    second_pass_order,
    second_pass_settings,
)
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.query.encoders import ColBERTQueryEncoder, QueryEncoderFactory
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.config.utils import get_config
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.integration, pytest.mark.requires_models, pytest.mark.slow]

QUERY = "what is the capital of France"
ANSWER = "Paris is the capital and largest city of France."
# The answer is retrieved last of three, behind two off-topic sentences.
TEXTS = [
    "Sourdough bread needs a starter of flour and water left to ferment.",
    "The tram line runs from the harbour to the old town every ten minutes.",
    ANSWER,
]


def _config(url: str):
    """The merged config the dispatcher hands its agents: the shipped
    config.json over a system config whose LateOn service is ``url``."""
    store = InMemoryConfigStore()
    store.initialize()
    config_manager = ConfigManager(store=store)
    config_manager.set_system_config(
        SystemConfig(inference_service_urls={"colbert_pylate": url})
    )
    return get_config(SYSTEM_TENANT_ID, config_manager)


@pytest.fixture
def lateon_url(remote_inference):
    QueryEncoderFactory._encoder_cache.clear()
    yield remote_inference.resolve("colbert_pylate").base_url
    QueryEncoderFactory._encoder_cache.clear()


def test_the_served_model_scores_the_answer_highest_and_fusion_lifts_it(lateon_url):
    model = ColBERTQueryEncoder(
        "lightonai/LateOn", embedding_dim=128, inference_service_url=lateon_url
    ).model
    query_tokens = np.asarray(model.encode([QUERY], is_query=True)[0])
    scores = [
        maxsim(query_tokens, np.asarray(matrix))
        for matrix in model.encode(TEXTS, is_query=False)
    ]

    fused = LateInteractionSecondPass(model, top_n=10).order(QUERY, TEXTS)

    assert scores.index(max(scores)) == 2
    # The model's first place lifts the answer from third to second: its
    # 1/63 + 1/61 passes whichever sentence the model puts last, and the
    # sentence retrieved first keeps the lead on 1/61 plus second or third.
    assert fused == [0, 2, 1]


@pytest.mark.asyncio
async def test_the_shipped_second_pass_reorders_documents_and_wiki_only(lateon_url):
    config = _config(lateon_url)

    assert second_pass_settings(config) == {
        "sources": ("document", "wiki"),
        "profile": "document_text_semantic",
        "overfetch": 10,
        "max_candidates": 100,
    }
    assert [
        await second_pass_order(config, source, QUERY, TEXTS)
        for source in ("document", "wiki", "video", "audio")
    ] == [[0, 2, 1], [0, 2, 1], [0, 1, 2], [0, 1, 2]]


@pytest.mark.asyncio
async def test_a_down_lateon_service_fails_the_search_naming_it():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    QueryEncoderFactory._encoder_cache.clear()
    try:
        with pytest.raises(InferenceServiceUnavailableError) as failure:
            await second_pass_order(_config(dead), "document", QUERY, TEXTS)
    finally:
        QueryEncoderFactory._encoder_cache.clear()

    assert str(failure.value).startswith(
        "remote ColBERT pooling sidecar unreachable for model 'lightonai/LateOn' "
        f"at {dead}"
    )
