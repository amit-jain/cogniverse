"""Router queries written by the real test LM from fixed tenant items."""

from __future__ import annotations

import dspy
import pytest

from cogniverse_synthetic.dspy_modules import dspy_router_query_writer
from cogniverse_synthetic.generators.base import GenerationTracker
from cogniverse_synthetic.generators.router_queries import RouterQueryGenerator

ITEMS = [
    {
        "source_id": "dd95bb382700f5aa2f17a1d6a8163ffd6ce4057b3c108e077ed34efb08e67691",
        "topic": "v_-6dz6tBH77I.mp4",
        "description": "An outdoor athletics meet seen through a wire mesh fence. "
        "A thrower in a blue vest spins twice inside the circle and releases a "
        "discus that lands far out on the grass while officials watch.",
        "profile_name": "video_embeddinggemma2_sv_chunk_30s",
        "profile_type": "video",
    },
    {
        "source_id": "fd9f426e5e2b9448ea01cdf5009736fb07bb8c90785086891b4c9a46d6ce6564",
        "topic": "tracked_video_audio.wav",
        "transcript": "I'm about to light a fire Bear Grylls style. Or at least "
        "try. Don't tell me I got it on the first try. Look at that, it caught.",
        "profile_name": "audio_clap_semantic",
        "profile_type": "audio",
    },
    {
        "source_id": "6d5b07f349612b0428ce3e9179c04f7e578651536432d4798858180647639057",
        "topic": "invoice_2024_03.pdf",
        "description": "Invoice from Acme Corp to Northwind Traders dated 14 March "
        "2024. Line items: 40 hours of consulting at 120 dollars, travel 310 "
        "dollars. Total due 5,110 dollars within 30 days.",
        "profile_name": "document_text_semantic",
        "profile_type": "document",
    },
]


@pytest.mark.integration
@pytest.mark.requires_lm
async def test_generated_router_queries_read_as_real_search_phrasing(
    ensure_served_llms, dspy_test_lm
):
    tracker = GenerationTracker(
        optimizer="router_queries", target_count=12, floor_count=1
    )
    generator = RouterQueryGenerator(
        query_writer=dspy_router_query_writer, writer_timeout_seconds=180
    )

    with dspy.context(lm=dspy_test_lm):
        rows = await generator.generate(
            ITEMS, target_count=12, generation_tracker=tracker
        )

    assert [(d.candidate, d.reason) for d in tracker.dropped_examples] == []
    assert [(r.label, r.kind, r.source_item_id, r.source_profile) for r in rows] == [
        (item["profile_type"], kind, item["source_id"], item["profile_name"])
        for item in ITEMS
        for kind in ("question", "short_phrase", "request", "description")
    ]
    for row in rows:
        lowered = row.query.lower()
        assert "dd95bb38" not in lowered and ".mp4" not in lowered
        assert ".wav" not in lowered and ".pdf" not in lowered
