"""Routing queries the served LM writes for the hardest known corpus topic."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cogniverse_foundation.config.unified_config import SyntheticGeneratorConfig
from cogniverse_synthetic.generators.routing import RoutingGenerator

_REPO_ROOT = Path(__file__).resolve().parents[3]

# A seeded-corpus topic whose first query from the served LM leaves out "some".
TOPIC = "several large, colorful bumper plates, some"
ENTITY = {"text": "several large, colorful bumper plates", "type": "CONCEPT"}
REQUIRED_SPANS = [
    ENTITY["text"],
    "several",
    "large",
    "colorful",
    "bumper",
    "plates",
    "some",
]


async def _not_called(*args):
    raise AssertionError("query generation calls neither the entity agent nor routing")


def _shipped_routing_generator() -> RoutingGenerator:
    payload = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
    synthetic = dict(payload["synthetic"])
    synthetic["tenant_id"] = "flywheel_org:production"
    config = SyntheticGeneratorConfig.from_dict(synthetic)
    return RoutingGenerator(
        entity_extractor=_not_called,
        routing_decider=_not_called,
        optimizer_config=config.get_optimizer_config("routing"),
    )


@pytest.mark.integration
@pytest.mark.requires_lm
async def test_served_lm_query_keeps_every_entity_and_topic_word(
    ensure_served_llms, dspy_test_lm
):
    generator = _shipped_routing_generator()

    query, metadata = await generator._generate_entity_query([ENTITY], TOPIC)

    assert [
        span
        for span in REQUIRED_SPANS
        if not re.search(rf"(?<!\w){re.escape(span)}(?!\w)", query, re.IGNORECASE)
    ] == []
    generation = metadata["_generation_metadata"]
    assert generation["source_topic"] == TOPIC
    assert generation["max_retries"] == 3
    assert generation["retry_count"] in {0, 1, 2}
