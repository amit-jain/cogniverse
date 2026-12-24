"""
Cogniverse SDK - Core interfaces for backend implementations.

This package defines the interfaces that backend implementations must satisfy.
It has zero dependencies and serves as the foundation for the entire system.
"""

from importlib.metadata import version

__version__ = version("cogniverse-sdk")

from cogniverse_sdk.document import (
    Document,
    SearchResult,
    SearchResultBatch,
    resolve_result_granularity,
)

__all__ = [
    "Document",
    "SearchResult",
    "SearchResultBatch",
    "resolve_result_granularity",
]
