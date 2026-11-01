"""Ground-truth extraction failures raise ``GroundTruthExtractionError``.

A failed extraction never comes back as ``expected_items=[]`` with
``confidence=0.0`` — that is the shape of a query that genuinely has no
ground truth. Only a successful extraction that finds nothing returns empty.
"""

from __future__ import annotations

import pytest

from cogniverse_evaluation.core.ground_truth import (
    BackendError,
    GroundTruthExtractionError,
    HybridGroundTruthStrategy,
    SchemaAwareGroundTruthStrategy,
    SchemaDiscoveryError,
)

pytestmark = pytest.mark.unit

_FIELDS = {"id_fields": ["video_id"], "text_fields": ["title"]}


class _Backend:
    """Search backend whose ``search`` either answers rows or fails."""

    schema_name = "video_test"

    def __init__(self, rows=None, error: Exception | None = None):
        self._rows = rows or []
        self._error = error

    async def search(self, **kwargs):
        if self._error is not None:
            raise self._error
        return self._rows


def _trace(query: str = "kite surfing") -> dict:
    return {"query": query, "metadata": {"schema": "video_test", "fields": _FIELDS}}


class TestSchemaAwareStrategy:
    @pytest.mark.asyncio
    async def test_search_failure_raises_naming_strategy_and_query(self):
        backend = _Backend(error=ConnectionError("vespa refused"))

        with pytest.raises(GroundTruthExtractionError) as info:
            await SchemaAwareGroundTruthStrategy().extract_ground_truth(
                _trace(), backend
            )

        err = info.value
        assert err.strategy == "SchemaAwareGroundTruthStrategy"
        assert err.query == "kite surfing"
        assert str(err) == (
            "SchemaAwareGroundTruthStrategy ground truth extraction for query "
            "'kite surfing' failed: BackendError: Search failed: vespa refused"
        )
        assert isinstance(err.__cause__, BackendError)
        assert isinstance(err.__cause__.__cause__, ConnectionError)

    @pytest.mark.asyncio
    async def test_schema_discovery_failure_raises(self):
        class _NoSchema:
            schema_name = "unknown_schema"

        with pytest.raises(GroundTruthExtractionError) as info:
            await SchemaAwareGroundTruthStrategy().extract_ground_truth(
                {"query": "q"}, _NoSchema()
            )

        assert isinstance(info.value.__cause__, SchemaDiscoveryError)
        assert str(info.value) == (
            "SchemaAwareGroundTruthStrategy ground truth extraction for query "
            "'q' failed: SchemaDiscoveryError: Could not discover schema fields "
            "for 'unknown_schema' using any available method"
        )

    @pytest.mark.asyncio
    async def test_successful_search_with_no_hits_returns_empty(self):
        result = await SchemaAwareGroundTruthStrategy().extract_ground_truth(
            _trace(), _Backend(rows=[])
        )

        assert result["expected_items"] == []
        assert result["confidence"] == 0.0
        assert result["source"] == "schema_aware_backend"
        assert result["metadata"]["total_results"] == 0


class TestHybridStrategy:
    @pytest.mark.asyncio
    async def test_every_strategy_failing_raises(self):
        backend = _Backend(error=ConnectionError("vespa refused"))

        with pytest.raises(GroundTruthExtractionError) as info:
            await HybridGroundTruthStrategy().extract_ground_truth(_trace(), backend)

        assert info.value.strategy == "HybridGroundTruthStrategy"
        assert str(info.value) == (
            "HybridGroundTruthStrategy ground truth extraction for query "
            "'kite surfing' failed: GroundTruthExtractionError: "
            "BackendGroundTruthStrategy ground truth extraction for query "
            "'kite surfing' failed: BackendError: Search failed: vespa refused"
        )

    @pytest.mark.asyncio
    async def test_no_backend_is_reported_by_source_not_raised(self):
        result = await HybridGroundTruthStrategy().extract_ground_truth(
            {"query": "q"}, None
        )

        assert result == {
            "expected_items": [],
            "confidence": 0.0,
            "source": "hybrid_no_backend",
            "metadata": {
                "error": "No backend provided for ground truth extraction",
                "strategies_tried": 2,
            },
        }

    @pytest.mark.asyncio
    async def test_successful_empty_search_returns_empty(self):
        result = await HybridGroundTruthStrategy().extract_ground_truth(
            _trace(), _Backend(rows=[])
        )

        assert result["expected_items"] == []
        assert result["confidence"] == 0.0
        assert result["source"] == "hybrid_schema_aware_backend"
        assert result["metadata"]["strategies_tried"] == 2
