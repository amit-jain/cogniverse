"""The fallbacks one request ran on, gathered for the span that records it.

A helper that fails while a request is served (a model, a search beside the
routed one, the artefact store) leaves the request answering with less. Each
such place names the fallback with ``record_degradation``; the request's own
span (``record_gateway_request``) records every one taken while
``collecting_degradations`` was open around it.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence

from cogniverse_foundation.telemetry.span_contract import (
    DEGRADED_ATTRIBUTE,
    DEGRADED_REASONS_ATTRIBUTE,
    GATEWAY_REQUEST_SPAN_NAME,
    OP_GATEWAY_REQUEST,
    record_span_io,
)


@dataclass(frozen=True)
class Degradation:
    """One fallback: its stable ``reason`` and what failed, as ``detail``."""

    reason: str
    detail: str


_collected: ContextVar[Optional[List[Degradation]]] = ContextVar(
    "request_degradations", default=None
)


@contextmanager
def collecting_degradations() -> Iterator[List[Degradation]]:
    """The fallbacks recorded while the block runs, in the order recorded,
    from this task and every thread or task started from it. A block opened
    inside another joins the enclosing one's collection."""
    active = _collected.get()
    if active is not None:
        yield active
        return
    collected: List[Degradation] = []
    token = _collected.set(collected)
    try:
        yield collected
    finally:
        _collected.reset(token)


def record_degradation(reason: str, detail: str) -> None:
    """Name a fallback the current request ran on. Outside
    ``collecting_degradations`` no request is collecting and nothing is
    kept."""
    collected = _collected.get()
    if collected is not None:
        collected.append(Degradation(reason, detail))


def degraded_reasons(degradations: Sequence[Degradation]) -> List[str]:
    """Each reason of ``degradations`` once, in the order first recorded."""
    return list(dict.fromkeys(d.reason for d in degradations))


def record_gateway_request(
    telemetry_manager: Any,
    *,
    tenant_id: str,
    query: str,
    routed_to: Optional[str],
    degradations: Sequence[Degradation],
    started_ns: int,
) -> None:
    """Record one gateway request on a ``cogniverse.gateway_request`` span
    running from ``started_ns`` (``time.time_ns()`` when it arrived) to now:
    the query on ``input.value``; ``routed_to`` and every fallback with its
    detail on ``output.value``; ``degraded`` and ``degraded_reasons``.

    The span is admitted at every telemetry level that records requests
    (component ``search_service``)."""
    reasons = degraded_reasons(degradations)
    with telemetry_manager.span(
        GATEWAY_REQUEST_SPAN_NAME,
        tenant_id=tenant_id,
        component="search_service",
        start_time=started_ns,
    ) as span:
        record_span_io(
            span,
            input_value=query,
            output={
                "routed_to": routed_to,
                "degraded": [
                    {"reason": d.reason, "detail": d.detail} for d in degradations
                ],
            },
            operation=OP_GATEWAY_REQUEST,
        )
        span.set_attribute(DEGRADED_ATTRIBUTE, bool(reasons))
        span.set_attribute(DEGRADED_REASONS_ATTRIBUTE, reasons)
