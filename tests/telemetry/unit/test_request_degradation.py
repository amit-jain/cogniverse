"""The fallbacks one request ran on, and the span that records them.

The collector is a context variable, so what a request records must reach its
own collection from worker threads and tasks it starts, and never another
request's. The span is recorded through a real ``TelemetryManager`` into an
in-memory exporter and read back attribute by attribute.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from cogniverse_foundation.telemetry.config import (
    BatchExportConfig,
    TelemetryConfig,
    TelemetryLevel,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
    degraded_reasons,
    record_degradation,
    record_gateway_request,
)
from cogniverse_foundation.telemetry.span_contract import (
    DEGRADED_ATTRIBUTE,
    DEGRADED_REASONS_ATTRIBUTE,
    GATEWAY_REQUEST_SPAN_NAME,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture(autouse=True)
def _reset_telemetry():
    TelemetryManager.reset()
    yield
    TelemetryManager.reset()


def _recording_manager(level: TelemetryLevel = TelemetryLevel.DETAILED):
    manager = TelemetryManager(
        TelemetryConfig(
            enabled=True,
            otlp_endpoint="http://localhost:4317",
            service_name="request-degradation-test",
            environment="test",
            level=level,
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("request-degradation-test")
    manager._get_tracer_for_project = lambda tenant_id, project_name=None: tracer  # type: ignore[assignment]
    return manager, exporter


def test_a_record_outside_any_request_is_dropped():
    record_degradation("entity_extraction_failed", "RuntimeError: down")
    with collecting_degradations() as collected:
        pass
    assert collected == []


def test_a_request_collects_in_order_and_a_nested_block_joins_it():
    with collecting_degradations() as outer:
        record_degradation("router_unavailable", "ConnectError: refused")
        with collecting_degradations() as inner:
            record_degradation("wiki_search_timed_out", "wiki search timed out")
        record_degradation("router_unavailable", "ConnectError: refused again")
    assert inner is outer
    assert outer == [
        Degradation("router_unavailable", "ConnectError: refused"),
        Degradation("wiki_search_timed_out", "wiki search timed out"),
        Degradation("router_unavailable", "ConnectError: refused again"),
    ]
    assert degraded_reasons(outer) == ["router_unavailable", "wiki_search_timed_out"]
    record_degradation("search_plan_unavailable", "after the block")
    assert len(outer) == 3


async def test_worker_threads_and_tasks_record_into_their_request():
    with collecting_degradations() as collected:
        await asyncio.to_thread(
            record_degradation, "entity_extraction_failed", "in a thread"
        )
        await asyncio.create_task(_record_later("query_rewrite_failed", "in a task"))
    assert collected == [
        Degradation("entity_extraction_failed", "in a thread"),
        Degradation("query_rewrite_failed", "in a task"),
    ]


async def _record_later(reason: str, detail: str) -> None:
    await asyncio.sleep(0)
    record_degradation(reason, detail)


async def test_concurrent_requests_each_collect_only_their_own():
    requests = 8
    barrier = asyncio.Barrier(requests)

    async def request(n: int):
        with collecting_degradations() as collected:
            await barrier.wait()
            await asyncio.to_thread(record_degradation, f"reason_{n}", f"thread {n}")
            await barrier.wait()
            record_degradation(f"reason_{n}", f"task {n}")
            await barrier.wait()
        return collected

    collections = await asyncio.gather(*(request(n) for n in range(requests)))
    assert collections == [
        [
            Degradation(f"reason_{n}", f"thread {n}"),
            Degradation(f"reason_{n}", f"task {n}"),
        ]
        for n in range(requests)
    ]


def test_a_degraded_request_span_names_each_fallback():
    manager, exporter = _recording_manager()
    record_gateway_request(
        manager,
        tenant_id="acme:prod",
        query="cooking videos",
        routed_to="search_agent",
        degradations=[
            Degradation("entity_extraction_failed", "RuntimeError: down"),
            Degradation("wiki_search_timed_out", "wiki search timed out after 2 s"),
            Degradation("entity_extraction_failed", "RuntimeError: still down"),
        ],
        started_ns=1_700_000_000_000_000_000,
    )
    (span,) = exporter.get_finished_spans()
    assert span.name == GATEWAY_REQUEST_SPAN_NAME
    assert span.start_time == 1_700_000_000_000_000_000
    attributes = dict(span.attributes)
    assert json.loads(attributes.pop("output.value")) == {
        "routed_to": "search_agent",
        "degraded": [
            {"reason": "entity_extraction_failed", "detail": "RuntimeError: down"},
            {
                "reason": "wiki_search_timed_out",
                "detail": "wiki search timed out after 2 s",
            },
            {
                "reason": "entity_extraction_failed",
                "detail": "RuntimeError: still down",
            },
        ],
    }
    assert attributes == {
        "tenant.id": "acme:prod",
        "service.name": "request-degradation-test",
        "environment": "test",
        "input.value": "cooking videos",
        "operation": "gateway_request",
        DEGRADED_ATTRIBUTE: True,
        DEGRADED_REASONS_ATTRIBUTE: (
            "entity_extraction_failed",
            "wiki_search_timed_out",
        ),
    }


def test_a_clean_request_span_says_it_did_not_degrade():
    manager, exporter = _recording_manager()
    record_gateway_request(
        manager,
        tenant_id="acme:prod",
        query="cooking videos",
        routed_to="search_agent",
        degradations=[],
        started_ns=1_700_000_000_000_000_000,
    )
    (span,) = exporter.get_finished_spans()
    attributes = dict(span.attributes)
    assert json.loads(attributes["output.value"]) == {
        "routed_to": "search_agent",
        "degraded": [],
    }
    assert (attributes[DEGRADED_ATTRIBUTE], attributes[DEGRADED_REASONS_ATTRIBUTE]) == (
        False,
        (),
    )


def test_the_request_span_is_recorded_at_the_basic_level():
    manager, exporter = _recording_manager(TelemetryLevel.BASIC)
    record_gateway_request(
        manager,
        tenant_id="acme:prod",
        query="cooking videos",
        routed_to=None,
        degradations=[Degradation("router_unavailable", "ConnectError: refused")],
        started_ns=1_700_000_000_000_000_000,
    )
    assert [
        (span.name, span.attributes[DEGRADED_REASONS_ATTRIBUTE])
        for span in exporter.get_finished_spans()
    ] == [(GATEWAY_REQUEST_SPAN_NAME, ("router_unavailable",))]
