"""Reviewed routing decisions in real Phoenix become router examples."""

from __future__ import annotations

import asyncio
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from cogniverse_agents.gateway_agent import fixed_source_decision
from cogniverse_agents.routing.annotation_storage import review_annotation_name
from cogniverse_finetuning.dataset.router_dataset import (
    ROUTING_AGENT_TYPE,
    RouterExample,
    routed_examples,
)
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_foundation.telemetry.span_contract import (
    OP_ROUTING,
    read_span_id,
    read_span_io,
    record_span_io,
)
from tests.utils.shipped_agents import SHIPPED_SOURCE_OF_AGENT

pytestmark = pytest.mark.integration

LABELS = ("video", "image", "audio", "document")
# The caption of a photo sent to a chat: the upload fixed its source.
CAPTION = "the discus thrower at sports day"
# Each routed query, the agent and source it went to, and how the source was
# decided.
DECISIONS = [
    ("man lifting", "search_agent", "video", "bound"),
    ("a yellow t", "image_search_agent", "image", "bound"),
    ("jazz piano solo", "audio_analysis_agent", "audio", "bound"),
    ("invoice from acme corp dated march 2024", "document_agent", "document", "bound"),
    (CAPTION, "image_search_agent", "image", fixed_source_decision("image").decision),
]


@pytest.fixture
def telemetry_manager(phoenix_container):
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    manager = TelemetryManager(
        TelemetryConfig(
            otlp_endpoint=phoenix_container["otlp_endpoint"],
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    yield manager
    manager.shutdown()


async def _routing_spans(provider, project, n):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        end = datetime.now(timezone.utc)
        spans = await provider.traces.get_all_spans(
            project=project,
            start_time=end - timedelta(hours=1),
            end_time=end,
            filters={"name": SPAN_NAME_ROUTING},
        )
        if len(spans) == n:
            return spans.sort_values("start_time")
        await asyncio.sleep(2)
    raise AssertionError(f"{n} routing spans not found in {project}")


async def _seed(telemetry_manager, phoenix_container, reviews):
    tenant_id = f"router_rt_{uuid.uuid4().hex[:8]}"
    project_name = "routing"
    project = f"cogniverse-{tenant_id}-{project_name}"
    telemetry_manager.register_project(
        tenant_id=tenant_id,
        project_name=project_name,
        otlp_endpoint=phoenix_container["grpc_endpoint"],
        http_endpoint=phoenix_container["http_endpoint"],
        use_sync_export=True,
    )
    for query, agent, modality, decided in DECISIONS:
        with telemetry_manager.span(
            name=SPAN_NAME_ROUTING, tenant_id=tenant_id, project_name=project_name
        ) as span:
            record_span_io(
                span,
                input_value=query,
                output={
                    "chosen_agent": agent,
                    "modality": modality,
                    "router_decision": decided,
                },
                operation=OP_ROUTING,
            )
        await asyncio.sleep(0.05)
    telemetry_manager.force_flush(timeout_millis=10000)
    provider = telemetry_manager.get_provider(
        tenant_id=tenant_id, project_name=project_name
    )
    spans = await _routing_spans(provider, project, len(DECISIONS))
    ids = {read_span_io(row)["input"]: read_span_id(row) for _, row in spans.iterrows()}
    for query, label, score, metadata in reviews:
        await provider.annotations.add_annotation(
            span_id=ids[query],
            name="routing_annotation",
            label=label,
            score=score,
            metadata=metadata,
            project=project,
        )
    return provider, project, ids


def _example(ids, query, label):
    return RouterExample(
        query=query,
        label=label,
        source="annotated",
        group=f"span:{ids[query]}",
        style="phrase" if len(query.split()) <= 4 else "description",
        origin=ids[query],
    )


async def _settled(provider, project, n):
    deadline = time.monotonic() + 60
    while True:
        examples = await routed_examples(
            provider, project, LABELS, SHIPPED_SOURCE_OF_AGENT
        )
        if len(examples) == n or time.monotonic() > deadline:
            return examples
        await asyncio.sleep(2)


@pytest.mark.asyncio
async def test_routed_examples_from_annotated_spans(
    phoenix_container, telemetry_manager
):
    provider, project, ids = await _seed(
        telemetry_manager,
        phoenix_container,
        [
            ("man lifting", "correct", 0.4, {}),
            ("a yellow t", "wrong", 0.95, {"suggested_agent": "search_agent"}),
            ("jazz piano solo", "correct_routing", 0.9, {}),
        ],
    )

    examples = await _settled(provider, project, 3)

    assert examples == [
        _example(ids, "man lifting", "video"),
        _example(ids, "a yellow t", "video"),
        _example(ids, "jazz piano solo", "audio"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "review",
    [("correct", 0.9, {}), ("wrong", 0.9, {"suggested_agent": "search_agent"})],
    ids=["approved", "another_agent_suggested"],
)
async def test_a_decision_whose_source_the_request_fixed_gives_no_example(
    phoenix_container, telemetry_manager, review
):
    """The same reviews on a routed query each give an example; on the
    caption of an upload, whose source the upload fixed, neither does."""
    provider, project, ids = await _seed(
        telemetry_manager,
        phoenix_container,
        [(CAPTION, *review), ("a yellow t", *review)],
    )

    examples = await _settled(provider, project, 1)

    end = datetime.now(timezone.utc)
    spans = await provider.traces.get_all_spans(
        project=project,
        start_time=end - timedelta(hours=1),
        end_time=end,
        filters={"name": SPAN_NAME_ROUTING},
    )
    reviews = await provider.annotations.get_annotations(
        spans_df=spans,
        project=project,
        annotation_names=[review_annotation_name(ROUTING_AGENT_TYPE)],
    )
    if "span_id" not in reviews.columns:
        reviews = reviews.reset_index()
    assert sorted(reviews["span_id"].astype(str)) == sorted(
        [ids[CAPTION], ids["a yellow t"]]
    )
    label = "video" if review[2] else "image"
    assert examples == [_example(ids, "a yellow t", label)]


@pytest.mark.asyncio
async def test_concurrent_reads_of_two_tenants_return_each_tenants_own_examples(
    phoenix_container, telemetry_manager
):
    first = await _seed(
        telemetry_manager,
        phoenix_container,
        [("man lifting", "correct", 0.9, {})],
    )
    second = await _seed(
        telemetry_manager,
        phoenix_container,
        [
            ("a yellow t", "correct", 0.9, {}),
            ("invoice from acme corp dated march 2024", "wrong", 0.9, {}),
        ],
    )
    await _settled(first[0], first[1], 1)
    await _settled(second[0], second[1], 1)

    calls = [
        routed_examples(provider, project, LABELS, SHIPPED_SOURCE_OF_AGENT)
        for provider, project, _ in (first, second, first, second)
    ]
    results = await asyncio.gather(*calls)

    mine = [_example(first[2], "man lifting", "video")]
    theirs = [_example(second[2], "a yellow t", "image")]
    assert results == [mine, theirs, mine, theirs]


@pytest.mark.asyncio
async def test_routed_examples_raise_when_phoenix_is_down():
    from cogniverse_telemetry_phoenix.provider import PhoenixProvider

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": "router_down",
            "http_endpoint": f"http://127.0.0.1:{port}",
            "grpc_endpoint": f"http://127.0.0.1:{port}",
        }
    )

    with pytest.raises(RuntimeError) as raised:
        await routed_examples(
            provider, "cogniverse-router_down", LABELS, SHIPPED_SOURCE_OF_AGENT
        )

    assert str(raised.value) == (
        "Failed to query every span from Phoenix project cogniverse-router_down"
    )
    assert type(raised.value.__cause__) is httpx.ConnectError
