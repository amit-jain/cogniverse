#!/usr/bin/env python3
"""
Custom Exception Classes for Generic Ingestion Pipeline.

Simplified exception hierarchy for any type of content ingestion.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
import requests


class PipelineException(Exception):
    """Base exception for all pipeline-related errors."""

    def __init__(self, message: str, context: dict[str, Any] | None = None):
        super().__init__(message)
        self.context = context or {}

    def __str__(self):
        if self.context:
            context_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{super().__str__()} (Context: {context_str})"
        return super().__str__()


class ContentProcessingError(PipelineException):
    """Raised when content processing fails."""

    def __init__(
        self,
        message: str,
        content_path: Path | None = None,
        stage: str | None = None,
        profile: str | None = None,
        **context,
    ):
        context.update(
            {
                "content_path": str(content_path) if content_path else None,
                "stage": stage,
                "profile": profile,
            }
        )
        super().__init__(message, context)


class EmbeddingGenerationError(PipelineException):
    """Raised when embedding generation fails.

    ``segment_id`` names the segment whose embedding failed, when one did.
    """

    def __init__(
        self,
        message: str,
        model_name: str | None = None,
        segment_count: int | None = None,
        embedding_type: str | None = None,
        **context,
    ):
        self.segment_id = context.get("segment_id")
        context.update(
            {
                "model_name": model_name,
                "segment_count": segment_count,
                "embedding_type": embedding_type,
            }
        )
        super().__init__(message, context)


class BackendError(PipelineException):
    """Raised when backend operations fail."""

    def __init__(
        self,
        message: str,
        backend_type: str | None = None,
        operation: str | None = None,
        schema: str | None = None,
        **context,
    ):
        context.update(
            {"backend_type": backend_type, "operation": operation, "schema": schema}
        )
        super().__init__(message, context)


class ProcessorError(PipelineException):
    """Raised when a processor fails."""

    def __init__(self, message: str, processor_type: str | None = None, **context):
        context["processor_type"] = processor_type
        super().__init__(message, context)


# Helper functions for common error patterns
def wrap_processor_error(
    processor_type: str, operation: str, original_exception: Exception
) -> ProcessorError:
    """Wrap an exception as a ProcessorError with context."""
    return ProcessorError(
        f"Processor {processor_type} failed during {operation}: {original_exception}",
        processor_type=processor_type,
        operation=operation,
        original_error=str(original_exception),
        original_type=type(original_exception).__name__,
    )


def wrap_content_error(
    content_path: Path, stage: str, profile: str, original_exception: Exception
) -> ContentProcessingError:
    """Wrap an exception as a ContentProcessingError with context."""
    return ContentProcessingError(
        f"Failed to process {content_path.name} at stage {stage}: {original_exception}",
        content_path=content_path,
        stage=stage,
        profile=profile,
        original_error=str(original_exception),
        original_type=type(original_exception).__name__,
    )


def wrap_embedding_error(
    model_name: str, original_exception: Exception
) -> EmbeddingGenerationError:
    """Wrap an exception as an EmbeddingGenerationError with context."""
    return EmbeddingGenerationError(
        f"Embedding generation failed for model {model_name}: {original_exception}",
        model_name=model_name,
        original_error=str(original_exception),
        original_type=type(original_exception).__name__,
    )


def wrap_backend_error(
    backend_type: str, operation: str, schema: str, original_exception: Exception
) -> BackendError:
    """Wrap an exception as a BackendError with context."""
    return BackendError(
        f"Backend {backend_type} failed during {operation}: {original_exception}",
        backend_type=backend_type,
        operation=operation,
        schema=schema,
        original_error=str(original_exception),
        original_type=type(original_exception).__name__,
    )


def failure_record(segment_id: str, error_type: str, error: str) -> dict[str, str]:
    """The record a run's result carries for a segment it did not index."""
    return {"segment_id": segment_id, "error_type": error_type, "error": error}


def segment_failure(segment_id: str, error: BaseException) -> dict[str, str]:
    """The record of ``segment_id`` failing with ``error``; ``error_type``
    names the root of the error's cause chain."""
    root = error
    while root.__cause__ is not None:
        root = root.__cause__
    return failure_record(segment_id, type(root).__name__, str(error))


class SegmentFailures(list[dict[str, str]]):
    """The failure records of one embedding run. A record appended directly
    (a document the backend rejected) counts as permanent."""

    def __init__(self) -> None:
        super().__init__()
        self._transient = 0

    def add(self, segment_id: str, error: BaseException) -> None:
        self.append(segment_failure(segment_id, error))
        self._transient += is_transient_failure(error)

    @property
    def transient(self) -> bool:
        """Whether something failed and another attempt can clear all of it."""
        return 0 < len(self) == self._transient


def describe_segment_failures(failures: Iterable[dict[str, str]]) -> str:
    """One line naming every failed segment, its error type and its error."""
    return "; ".join(
        f"{f['segment_id']}: {f['error_type']}: {f['error']}" for f in failures
    )


def is_transient_failure(error: BaseException) -> bool:
    """Whether another attempt can succeed: a transport error, a timeout or an
    HTTP 5xx somewhere in ``error``'s cause chain. An HTTP 4xx, malformed
    input and everything else are permanent."""
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, (requests.HTTPError, httpx.HTTPStatusError)):
            response = current.response
            return response is not None and response.status_code >= 500
        if isinstance(
            current,
            (
                requests.ConnectionError,
                requests.Timeout,
                httpx.TransportError,
                ConnectionError,
                TimeoutError,
            ),
        ):
            return True
        current = current.__cause__
    return False
