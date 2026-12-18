"""Where the embedding generator's feeder cuts a source's documents into feeds."""

from __future__ import annotations

import pytest

from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    FEED_BATCH_SIZE,
    FeedBatches,
)
from cogniverse_sdk.document import ContentType, Document

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.mark.parametrize(
    ("count", "feeds"),
    [
        (0, []),
        (1, [1]),
        (FEED_BATCH_SIZE, [FEED_BATCH_SIZE]),
        (2 * FEED_BATCH_SIZE, [FEED_BATCH_SIZE, FEED_BATCH_SIZE]),
        (2 * FEED_BATCH_SIZE + 1, [FEED_BATCH_SIZE, FEED_BATCH_SIZE, 1]),
    ],
)
def test_documents_feed_in_full_batches_then_the_rest(count, feeds):
    """Each feed carries the next documents in order; a full feed happens as
    its last document is added, the rest at flush, and an empty flush feeds
    nothing. The fed count is what each feed reports, here one rejection per
    full feed."""
    errors: list = []
    fed: list[list[str]] = []

    def feed(documents, errors):
        fed.append([document.id for document in documents])
        assert errors is errors_seen
        return len(documents) - (len(documents) == FEED_BATCH_SIZE)

    errors_seen = errors
    batches = FeedBatches(feed, errors)
    full = [
        batches.add(Document(id=f"doc{n:03d}", content_type=ContentType.DOCUMENT))
        for n in range(count)
    ]
    batches.flush()
    batches.flush()

    ids = [f"doc{n:03d}" for n in range(count)]
    starts = range(0, count, FEED_BATCH_SIZE)
    assert fed == [ids[start : start + size] for start, size in zip(starts, feeds)]
    assert full == [(n + 1) % FEED_BATCH_SIZE == 0 for n in range(count)]
    assert batches.fed == sum(size - (size == FEED_BATCH_SIZE) for size in feeds)
