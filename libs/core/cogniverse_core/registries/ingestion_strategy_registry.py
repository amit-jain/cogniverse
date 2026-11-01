"""Ingestion strategy classes discovered through the
``cogniverse.ingestion.strategies`` entry-point group.

The package that implements the strategies registers each class under its
class name, e.g.::

    [project.entry-points."cogniverse.ingestion.strategies"]
    FrameSegmentationStrategy = "cogniverse_runtime.ingestion.strategies:FrameSegmentationStrategy"

A profile's ``strategies.<kind>.class`` names one of them.
"""

from __future__ import annotations

from typing import Any

from cogniverse_foundation.registry import EntryPointRegistry


class IngestionStrategyRegistry(EntryPointRegistry[Any]):
    """Registry of ingestion strategy classes keyed by class name."""

    _entry_point_group = "cogniverse.ingestion.strategies"
    _label = "ingestion strategy"
