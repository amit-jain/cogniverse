"""Delivery detection against the served text embedder.

The unit tests stub ``_embed_text``, so they cannot catch the similarity scale
moving under the real model. EmbeddingGemma 2 puts an action that names no
destination near 0.65 and one that names it above 0.73, where another model's
threshold would send every result everywhere or nowhere. These tests pin the
exact destination set per post-action against the live model.
"""

import pytest

import cogniverse_runtime.job_executor as je
from cogniverse_foundation.config.text_embedding import TextEmbedder
from cogniverse_runtime.job_executor import _detect_deliveries

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _fresh_delivery_embeddings(monkeypatch):
    """Destination embeddings memoize per-process; force a clean recompute
    so these tests always exercise the real embedding round-trip."""
    monkeypatch.setattr(je, "_delivery_embeddings", {}, raising=True)


@pytest.mark.parametrize(
    "action,expected",
    [
        ("save to wiki", ["wiki"]),
        ("summarize and save to wiki", ["wiki"]),
        ("summarize and send on Telegram", ["telegram"]),
        ("send me a summary on Telegram", ["telegram"]),
        ("save to wiki and send on telegram", ["telegram", "wiki"]),
        ("message me the result", ["telegram"]),
        ("store this in the knowledge base", ["wiki"]),
        ("create a detailed report", []),
        ("find related documents", []),
        ("write a short poem about it", []),
    ],
)
def test_detect_deliveries_on_the_served_model(text_embedder_url, action, expected):
    embedder = TextEmbedder(
        model="google/embeddinggemma-2",
        service="vllm_omni_embed",
        url=text_embedder_url,
    )
    assert sorted(_detect_deliveries(action, embedder)) == expected
