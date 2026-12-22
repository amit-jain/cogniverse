"""The quality monitor warns when a tenant's searches run degraded, against
real Phoenix.

Gateway request spans are written by the production writer the dispatcher
records every request with (``record_gateway_request``) and exported to a
Phoenix container the test owns. The monitor reads them back through the
deployment's Phoenix provider, behind a forwarding proxy so a test can fail
the span read or the warning write at the boundary. Every warning is read
back from the Phoenix dataset it was appended to.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

import cogniverse_foundation.telemetry.manager as telemetry_manager_module
from cogniverse_agents.routing.config import DegradedSearchConfig
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.telemetry.config import BatchExportConfig, TelemetryConfig
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.providers.base import DatasetNotFoundError
from cogniverse_foundation.telemetry.registry import get_telemetry_registry
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    record_gateway_request,
)
from cogniverse_foundation.telemetry.span_contract import GATEWAY_REQUEST_SPAN_NAME
from cogniverse_runtime.quality_monitor import (
    DegradedSearchWarningNotStored,
    DegradedSearchWindow,
    GatewayRequestsUnreadable,
    QualityMonitor,
    degraded_search_dataset_name,
)
from cogniverse_runtime.quality_monitor_cli import _build_phoenix_provider
from tests.utils.http_fault_proxy import InterceptFaultProxy

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast, pytest.mark.no_shared_vespa]

SHIPPED = DegradedSearchConfig()
GLINER_DOWN = Degradation("entity_extraction_failed", "RuntimeError: GLiNER down")
WIKI_TIMED_OUT = Degradation("wiki_search_timed_out", "wiki search timed out after 2 s")
REWRITE_TIMED_OUT = Degradation("query_rewrite_timed_out", "no rewrite within 2.8 s")
ROUTER_DOWN = Degradation("router_unavailable", "ConnectError: refused")

# Twenty requests, six of them degraded: three without GLiNER, two whose wiki
# search timed out, one with both (its repeated GLiNER failure is one reason).
WARNING_TRAFFIC = (
    [[GLINER_DOWN]] * 3
    + [[WIKI_TIMED_OUT]] * 2
    + [[GLINER_DOWN, WIKI_TIMED_OUT, GLINER_DOWN]]
    + [[]] * 14
)
# Twenty requests, four degraded: under the shipped share.
QUIET_TRAFFIC = [[REWRITE_TIMED_OUT]] * 4 + [[]] * 16
# Twenty requests, five degraded: the shipped share exactly.
THRESHOLD_TRAFFIC = [[ROUTER_DOWN]] * 5 + [[]] * 15
# Five requests, every one degraded: under the shipped request floor.
SPARSE_TRAFFIC = [[ROUTER_DOWN]] * 5

SEARCH_SPAN_READ = ("GET", "/spans")
WARNING_WRITE = ("POST", "/v1/datasets/upload")


@pytest.fixture(scope="module")
def phoenix_proxy(phoenix_container):
    with InterceptFaultProxy(phoenix_container["http_endpoint"]) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def telemetry(phoenix_container):
    """The global telemetry manager: spans export to the test's Phoenix."""
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    manager = TelemetryManager(
        config=TelemetryConfig(
            otlp_endpoint=phoenix_container["otlp_endpoint"],
            provider_config={
                "http_endpoint": phoenix_container["http_endpoint"],
                "grpc_endpoint": phoenix_container["grpc_endpoint"],
            },
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    telemetry_manager_module._telemetry_manager = manager
    yield manager
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


@pytest.fixture(autouse=True)
def _forward_every_request(phoenix_proxy):
    phoenix_proxy.intercept = None
    yield
    phoenix_proxy.intercept = None


def _tenant(name: str) -> str:
    return canonical_tenant_id(f"degraded{name}{uuid4().hex[:8]}")


def _monitor(tenant_id, http_endpoint, grpc_endpoint) -> QualityMonitor:
    return QualityMonitor(
        tenant_id=tenant_id,
        runtime_url="http://127.0.0.1:9",
        phoenix_http_endpoint=http_endpoint,
        llm_base_url="http://127.0.0.1:9/v1",
        llm_model="unused",
        golden_dataset_path="",
        telemetry_provider=_build_phoenix_provider(
            tenant_id=tenant_id,
            http_endpoint=http_endpoint,
            grpc_endpoint=grpc_endpoint,
        ),
        degraded_search=SHIPPED,
    )


def _proxied_monitor(tenant_id, phoenix_container, proxy) -> QualityMonitor:
    return _monitor(tenant_id, proxy.url, phoenix_container["grpc_endpoint"])


async def _record(telemetry, tenant_id, traffic, phoenix_container) -> datetime:
    """Record ``traffic`` (one list of fallbacks per request) as the tenant's
    gateway requests and wait until Phoenix serves every one of them; the
    time after the last one."""
    for number, degradations in enumerate(traffic):
        record_gateway_request(
            telemetry,
            tenant_id=tenant_id,
            query=f"cooking videos {number}",
            routed_to="search_agent",
            degradations=degradations,
            started_ns=time.time_ns(),
        )
    telemetry.force_flush(timeout_millis=10000)
    recorded_by = datetime.now(timezone.utc) + timedelta(seconds=1)
    provider = _build_phoenix_provider(
        tenant_id=tenant_id,
        http_endpoint=phoenix_container["http_endpoint"],
        grpc_endpoint=phoenix_container["grpc_endpoint"],
    )
    project = telemetry.config.get_project_name(tenant_id)
    deadline = time.monotonic() + 60
    while True:
        served = await provider.traces.get_all_spans(
            project=project,
            start_time=recorded_by - timedelta(minutes=10),
            end_time=recorded_by,
            filters={"name": GATEWAY_REQUEST_SPAN_NAME},
        )
        if len(served) == len(traffic):
            return recorded_by
        assert time.monotonic() < deadline, (
            f"Phoenix served {len(served)} of {len(traffic)} gateway requests "
            f"of {tenant_id} after 60 s"
        )
        await asyncio.sleep(1)


async def _stored_warnings(tenant_id, phoenix_container):
    provider = _build_phoenix_provider(
        tenant_id=tenant_id,
        http_endpoint=phoenix_container["http_endpoint"],
        grpc_endpoint=phoenix_container["grpc_endpoint"],
    )
    frame = await provider.datasets.get_dataset(degraded_search_dataset_name(tenant_id))
    return [json.loads(row["input"]["payload"]) for _, row in frame.iterrows()]


def _window(tenant_id, now, requests, degraded, reasons) -> DegradedSearchWindow:
    return DegradedSearchWindow(
        tenant_id=tenant_id,
        window_start=now - timedelta(minutes=SHIPPED.window_minutes),
        window_end=now,
        request_count=requests,
        degraded_count=degraded,
        reasons=reasons,
        share_threshold=SHIPPED.share_threshold,
        min_requests=SHIPPED.min_requests,
    )


def _warning_lines(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.quality_monitor"
        and record.levelno == logging.ERROR
    ]


def _dead_endpoint() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


async def test_a_raised_share_of_degraded_searches_is_warned_and_stored(
    telemetry, phoenix_container, phoenix_proxy, caplog
):
    tenant = _tenant("warned")
    now = await _record(telemetry, tenant, WARNING_TRAFFIC, phoenix_container)
    monitor = _proxied_monitor(tenant, phoenix_container, phoenix_proxy)

    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.quality_monitor"):
        window = await monitor.check_degraded_searches(now=now)

    assert window == _window(
        tenant,
        now,
        20,
        6,
        (("entity_extraction_failed", 4), ("wiki_search_timed_out", 3)),
    )
    assert (window.degraded_share, window.warns) == (0.3, True)
    start = (now - timedelta(minutes=15)).isoformat()
    assert _warning_lines(caplog) == [
        f"Degraded searches for tenant {tenant}: 6 of 20 gateway requests "
        f"(30.0%) between {start} and {now.isoformat()} ran on a fallback, at "
        "or above the 25.0% threshold; top reasons: entity_extraction_failed "
        "(4), wiki_search_timed_out (3)"
    ]
    assert await _stored_warnings(tenant, phoenix_container) == [
        {
            "tenant_id": tenant,
            "window_start": start,
            "window_end": now.isoformat(),
            "request_count": 20,
            "degraded_count": 6,
            "degraded_share": 0.3,
            "share_threshold": 0.25,
            "min_requests": 20,
            "reasons": [["entity_extraction_failed", 4], ["wiki_search_timed_out", 3]],
        }
    ]


async def test_a_share_that_reaches_the_threshold_exactly_is_warned(
    telemetry, phoenix_container, phoenix_proxy
):
    tenant = _tenant("threshold")
    now = await _record(telemetry, tenant, THRESHOLD_TRAFFIC, phoenix_container)

    window = await _proxied_monitor(
        tenant, phoenix_container, phoenix_proxy
    ).check_degraded_searches(now=now)

    assert (window, window.warns) == (
        _window(tenant, now, 20, 5, (("router_unavailable", 5),)),
        True,
    )
    assert [
        (w["request_count"], w["degraded_count"], w["reasons"])
        for w in await _stored_warnings(tenant, phoenix_container)
    ] == [(20, 5, [["router_unavailable", 5]])]


@pytest.mark.parametrize(
    "traffic, expected",
    [
        (QUIET_TRAFFIC, (20, 4, (("query_rewrite_timed_out", 4),))),
        (SPARSE_TRAFFIC, (5, 5, (("router_unavailable", 5),))),
    ],
    ids=["share-below-threshold", "fewer-requests-than-the-floor"],
)
async def test_a_tenant_under_the_threshold_or_the_floor_gets_no_warning(
    telemetry, phoenix_container, phoenix_proxy, caplog, traffic, expected
):
    tenant = _tenant("quiet")
    now = await _record(telemetry, tenant, traffic, phoenix_container)

    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.quality_monitor"):
        window = await _proxied_monitor(
            tenant, phoenix_container, phoenix_proxy
        ).check_degraded_searches(now=now)

    assert (window, window.warns) == (_window(tenant, now, *expected), False)
    assert _warning_lines(caplog) == []
    with pytest.raises(DatasetNotFoundError):
        await _stored_warnings(tenant, phoenix_container)


async def test_two_tenants_checked_together_each_count_only_their_own_requests(
    telemetry, phoenix_container, phoenix_proxy
):
    warned, quiet = _tenant("concurrentwarned"), _tenant("concurrentquiet")
    await _record(telemetry, warned, WARNING_TRAFFIC, phoenix_container)
    now = await _record(telemetry, quiet, QUIET_TRAFFIC, phoenix_container)

    windows = await asyncio.gather(
        *(
            _proxied_monitor(
                tenant, phoenix_container, phoenix_proxy
            ).check_degraded_searches(now=now)
            for tenant in (warned, quiet, warned, quiet)
        )
    )

    expected_warned = _window(
        warned,
        now,
        20,
        6,
        (("entity_extraction_failed", 4), ("wiki_search_timed_out", 3)),
    )
    expected_quiet = _window(quiet, now, 20, 4, (("query_rewrite_timed_out", 4),))
    assert windows == [expected_warned, expected_quiet] * 2
    assert [
        (w["tenant_id"], w["request_count"], w["degraded_count"])
        for w in await _stored_warnings(warned, phoenix_container)
    ] == [(warned, 20, 6), (warned, 20, 6)]
    with pytest.raises(DatasetNotFoundError):
        await _stored_warnings(quiet, phoenix_container)


async def test_an_unreachable_phoenix_raises_naming_the_tenant_and_window(
    telemetry, phoenix_container
):
    tenant = _tenant("unreachable")
    now = datetime.now(timezone.utc)
    monitor = _monitor(tenant, _dead_endpoint(), phoenix_container["grpc_endpoint"])

    with pytest.raises(GatewayRequestsUnreadable) as raised:
        await monitor.check_degraded_searches(now=now)

    start = (now - timedelta(minutes=15)).isoformat()
    project = telemetry.config.get_project_name(tenant)
    assert str(raised.value) == (
        f"Could not read the gateway requests of tenant {tenant} between "
        f"{start} and {now.isoformat()}: RuntimeError: Failed to query every "
        f"span from Phoenix project {project}"
    )
    assert (raised.value.tenant_id, raised.value.window_end) == (tenant, now)


async def test_a_failing_span_read_raises_and_stores_no_warning(
    telemetry, phoenix_container
):
    tenant = _tenant("failingread")
    now = await _record(telemetry, tenant, WARNING_TRAFFIC, phoenix_container)
    with InterceptFaultProxy(phoenix_container["http_endpoint"]) as failing:
        failing.intercept = lambda method, path, body: (
            (503, {"detail": "phoenix overloaded"})
            if method == SEARCH_SPAN_READ[0] and SEARCH_SPAN_READ[1] in path
            else None
        )
        with pytest.raises(GatewayRequestsUnreadable) as raised:
            await _proxied_monitor(
                tenant, phoenix_container, failing
            ).check_degraded_searches(now=now)
        span_reads = [path for method, path, _ in failing.requests if "/spans" in path]

    assert (raised.value.tenant_id, raised.value.window_end) == (tenant, now)
    assert type(raised.value.__cause__) is RuntimeError
    assert len(span_reads) == 1
    with pytest.raises(DatasetNotFoundError):
        await _stored_warnings(tenant, phoenix_container)


async def test_a_warning_that_cannot_be_stored_raises_after_it_is_logged(
    telemetry, phoenix_container, caplog
):
    tenant = _tenant("unstored")
    now = await _record(telemetry, tenant, WARNING_TRAFFIC, phoenix_container)
    with InterceptFaultProxy(phoenix_container["http_endpoint"]) as failing:
        failing.intercept = lambda method, path, body: (
            (503, {"detail": "phoenix overloaded"})
            if (method, path.split("?")[0]) == WARNING_WRITE
            else None
        )
        with (
            caplog.at_level(logging.ERROR, logger="cogniverse_runtime.quality_monitor"),
            pytest.raises(DegradedSearchWarningNotStored) as raised,
        ):
            await _proxied_monitor(
                tenant, phoenix_container, failing
            ).check_degraded_searches(now=now)
        upload = f"{failing.url}/v1/datasets/upload?sync=true"

    dataset = degraded_search_dataset_name(tenant)
    assert str(raised.value) == (
        f"Could not append the degraded-search warning of tenant {tenant} to "
        f"dataset {dataset}: HTTPStatusError: Server error '503 Service "
        f"Unavailable' for url '{upload}'\nFor more information check: "
        "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503"
    )
    assert (raised.value.tenant_id, raised.value.dataset) == (tenant, dataset)
    start = (now - timedelta(minutes=15)).isoformat()
    assert _warning_lines(caplog) == [
        f"Degraded searches for tenant {tenant}: 6 of 20 gateway requests "
        f"(30.0%) between {start} and {now.isoformat()} ran on a fallback, at "
        "or above the 25.0% threshold; top reasons: entity_extraction_failed "
        "(4), wiki_search_timed_out (3)"
    ]
    with pytest.raises(DatasetNotFoundError):
        await _stored_warnings(tenant, phoenix_container)


async def test_the_scheduled_check_logs_a_failed_read_and_keeps_running(
    telemetry, phoenix_container, caplog
):
    tenant = _tenant("watched")
    monitor = _monitor(tenant, _dead_endpoint(), phoenix_container["grpc_endpoint"])

    with caplog.at_level(logging.ERROR, logger="cogniverse_runtime.quality_monitor"):
        watch = asyncio.create_task(monitor._watch_degraded_searches())
        deadline = time.monotonic() + 30
        while not _warning_lines(caplog) and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        still_running = not watch.done()
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)

    (line,) = _warning_lines(caplog)
    assert line.startswith(
        f"Degraded-search check failed for tenant {tenant}; next check in "
        f"900s: GatewayRequestsUnreadable: Could not read the gateway requests "
        f"of tenant {tenant} between "
    )
    assert still_running is True
