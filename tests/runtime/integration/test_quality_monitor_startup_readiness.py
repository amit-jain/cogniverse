"""Quality-monitor startup readiness against the real Vespa config store."""

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from cogniverse_runtime.quality_monitor_cli import (
    _wait_for_runtime_ready,
    _wait_for_telemetry_manager,
)
from cogniverse_runtime.routers import health
from cogniverse_runtime.startup_wait import RUNTIME_READY_ROUTE

pytestmark = pytest.mark.integration


def test_requests_outage_retries_until_exact_manager_recovers():
    expected_manager = object()
    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise requests.ConnectionError(
                f"config endpoint refused attempt {attempts}"
            )
        return expected_manager

    manager = _wait_for_telemetry_manager(
        get_manager=get_manager,
        timeout_seconds=1,
        poll_interval_seconds=0.001,
    )

    assert manager is expected_manager
    assert attempts == 3


def test_requests_outage_keeps_retrying_past_timeout_and_logs_exact_failure_once(
    caplog,
):
    expected_manager = object()
    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise requests.ConnectionError("config endpoint refused")
        return expected_manager

    with caplog.at_level("WARNING"):
        manager = _wait_for_telemetry_manager(
            get_manager=get_manager,
            timeout_seconds=0,
            poll_interval_seconds=0,
        )

    assert manager is expected_manager
    assert attempts == 3
    assert [record.levelname for record in caplog.records] == [
        "ERROR",
        "WARNING",
    ]
    assert [record.message for record in caplog.records] == [
        "Telemetry configuration dependency was not ready after 1 attempt "
        "within 0.0s: ConnectionError: config endpoint refused; keeping the "
        "sidecar alive and retrying",
        "Telemetry configuration dependency is still not ready (attempt 2, "
        "retrying in 0.0s): ConnectionError: config endpoint refused",
    ]


def test_concurrent_waiters_keep_independent_attempts_and_managers():
    waiter_count = 12
    first_attempt = threading.Barrier(waiter_count)
    expected_managers = [object() for _ in range(waiter_count)]
    attempt_counts = [0] * waiter_count

    def wait(index):
        def get_manager():
            attempt_counts[index] += 1
            if attempt_counts[index] == 1:
                first_attempt.wait(timeout=5)
            if attempt_counts[index] < 3:
                raise requests.ConnectionError(
                    f"waiter {index} attempt {attempt_counts[index]}"
                )
            return expected_managers[index]

        return _wait_for_telemetry_manager(
            get_manager=get_manager,
            timeout_seconds=2,
            poll_interval_seconds=0.001,
        )

    with ThreadPoolExecutor(max_workers=waiter_count) as executor:
        observed_managers = list(executor.map(wait, range(waiter_count)))

    assert all(
        observed is expected
        for observed, expected in zip(observed_managers, expected_managers)
    )
    assert attempt_counts == [3] * waiter_count


def test_real_vespa_config_outage_recovers_to_exact_manager(config_manager):
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.telemetry.manager import (
        TelemetryManager,
        get_telemetry_manager,
    )
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
    from cogniverse_vespa.config.config_store import VespaConfigStore

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        unavailable_port = reserved.getsockname()[1]

    unavailable_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://127.0.0.1",
            backend_port=unavailable_port,
        )
    )
    attempts = 0
    boundary_errors = []

    def get_manager():
        nonlocal attempts
        attempts += 1
        active_manager = unavailable_manager if attempts < 3 else config_manager
        try:
            return get_telemetry_manager(active_manager)
        except ConfigStoreUnavailableError as error:
            boundary_errors.append(error)
            raise

    TelemetryManager.reset()
    try:
        expected_config = config_manager.get_telemetry_config("system:system")
        manager = _wait_for_telemetry_manager(
            get_manager=get_manager,
            timeout_seconds=5,
            poll_interval_seconds=0.01,
        )

        assert attempts == 3
        assert [(type(error), type(error.__cause__)) for error in boundary_errors] == [
            (ConfigStoreUnavailableError, requests.ConnectionError),
            (ConfigStoreUnavailableError, requests.ConnectionError),
        ]
        assert manager.config == expected_config
        assert get_telemetry_manager(config_manager) is manager
    finally:
        TelemetryManager.reset()


def test_startup_loads_exact_telemetry_config_from_vespa(config_manager):
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.telemetry.manager import (
        TelemetryManager,
        get_telemetry_manager,
    )

    expected_config = config_manager.get_telemetry_config(SYSTEM_TENANT_ID)
    TelemetryManager.reset()
    try:
        manager = _wait_for_telemetry_manager(
            get_manager=lambda: get_telemetry_manager(config_manager),
            timeout_seconds=5,
            poll_interval_seconds=0.01,
        )

        assert manager.config == expected_config
        assert get_telemetry_manager(config_manager) is manager
    finally:
        TelemetryManager.reset()


NOT_READY = (503, {"status": "not_ready", "reason": "No backends registered"})
READY = (200, {"status": "ready", "backends": 1})


class _Runtime:
    """An HTTP server answering the runtime's readiness route from ``replies``
    in turn, the last one for good, and 404 on every other path. A reply may
    be a callable returning ``(status, body)``."""

    def __init__(self, replies: list, port: int = 0) -> None:
        self.paths: list[str] = []
        runtime = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                runtime.paths.append(self.path)
                if self.path != RUNTIME_READY_ROUTE:
                    status, body = 404, {"detail": "Not Found"}
                else:
                    asked = sum(path == RUNTIME_READY_ROUTE for path in runtime.paths)
                    reply = replies[min(asked, len(replies)) - 1]
                    status, body = reply() if callable(reply) else reply
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _ready_reply(runtime: _Runtime, **settings) -> dict:
    """What the wait on ``runtime`` returns. The wait never gives up, so it
    runs on a thread and one that is still waiting fails here."""
    replies: list = []
    waiter = threading.Thread(
        target=lambda: replies.append(
            _wait_for_runtime_ready(runtime_url=runtime.url, **settings)
        ),
        daemon=True,
    )
    waiter.start()
    waiter.join(timeout=20)
    assert not waiter.is_alive(), f"still waiting after asking {runtime.paths[:5]}"
    return replies[0]


def _unavailable(url: str) -> str:
    return (
        "HTTPError: 503 Server Error: Service Unavailable for url: "
        f"{url}{RUNTIME_READY_ROUTE}"
    )


def test_the_route_the_monitor_waits_on_is_the_runtimes_readiness_route():
    assert [
        route.path
        for route in health.router.routes
        if route.endpoint is health.readiness_probe
    ] == [RUNTIME_READY_ROUTE]
    assert RUNTIME_READY_ROUTE == "/health/ready"


def test_the_wait_returns_the_reply_of_a_runtime_that_became_ready(caplog):
    runtime = _Runtime([NOT_READY, NOT_READY, READY])
    try:
        with caplog.at_level("WARNING"):
            reply = _ready_reply(
                runtime, timeout_seconds=30, poll_interval_seconds=0.001
            )
    finally:
        runtime.close()

    assert reply == {"status": "ready", "backends": 1}
    assert runtime.paths == [RUNTIME_READY_ROUTE] * 3
    assert [(record.levelname, record.message) for record in caplog.records] == [
        (
            "WARNING",
            f"Runtime readiness dependency is not ready (attempt {attempt}, "
            f"retrying in 0.0s): {_unavailable(runtime.url)}",
        )
        for attempt in (1, 2)
    ]


def test_a_runtime_url_ending_in_a_slash_asks_the_same_route():
    runtime = _Runtime([READY])
    try:
        runtime.url += "/"
        reply = _ready_reply(runtime, timeout_seconds=30, poll_interval_seconds=0)
    finally:
        runtime.close()

    assert reply == {"status": "ready", "backends": 1}
    assert runtime.paths == [RUNTIME_READY_ROUTE]


def test_the_wait_outlasts_a_runtime_that_is_not_listening_yet(caplog):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    replies: list = []
    waiter = threading.Thread(
        target=lambda: replies.append(
            _wait_for_runtime_ready(
                runtime_url=url, timeout_seconds=30, poll_interval_seconds=0.05
            )
        ),
        daemon=True,
    )

    with caplog.at_level("WARNING"):
        waiter.start()
        deadline = time.monotonic() + 20
        while not caplog.records and time.monotonic() < deadline:
            time.sleep(0.01)
        runtime = _Runtime([READY], port=port)
        try:
            waiter.join(timeout=20)
        finally:
            runtime.close()

    assert not waiter.is_alive(), f"still waiting after asking {runtime.paths[:5]}"
    assert replies == [{"status": "ready", "backends": 1}]
    assert runtime.paths == [RUNTIME_READY_ROUTE]
    assert caplog.records[0].message.startswith(
        "Runtime readiness dependency is not ready (attempt 1, retrying in 0.1s): "
        f"ConnectionError: HTTPConnectionPool(host='127.0.0.1', port={port}): "
        f"Max retries exceeded with url: {RUNTIME_READY_ROUTE} "
    )
    assert {
        record.message.split("): ")[1].split(":")[0] for record in caplog.records
    } == {"ConnectionError"}


def test_a_runtime_not_ready_past_the_grace_window_is_logged_once_and_waited_for(
    caplog,
):
    runtime = _Runtime([NOT_READY, NOT_READY, READY])
    try:
        with caplog.at_level("WARNING"):
            reply = _ready_reply(runtime, timeout_seconds=0, poll_interval_seconds=0)
    finally:
        runtime.close()

    assert reply == {"status": "ready", "backends": 1}
    assert [(record.levelname, record.message) for record in caplog.records] == [
        (
            "ERROR",
            "Runtime readiness dependency was not ready after 1 attempt within "
            f"0.0s: {_unavailable(runtime.url)}; keeping the sidecar alive and "
            "retrying",
        ),
        (
            "WARNING",
            "Runtime readiness dependency is still not ready (attempt 2, retrying "
            f"in 0.0s): {_unavailable(runtime.url)}",
        ),
    ]


def test_a_runtime_that_hangs_costs_one_probe_timeout_and_is_asked_again(caplog):
    released = threading.Event()

    def hang():
        released.wait(timeout=20)
        return READY

    runtime = _Runtime([hang, READY])
    began = time.monotonic()
    try:
        with caplog.at_level("WARNING"):
            reply = _ready_reply(
                runtime,
                timeout_seconds=30,
                poll_interval_seconds=0.001,
                probe_timeout_seconds=0.3,
            )
        waited = time.monotonic() - began
    finally:
        released.set()
        runtime.close()

    assert reply == {"status": "ready", "backends": 1}
    assert runtime.paths == [RUNTIME_READY_ROUTE] * 2
    assert waited < 5
    port = runtime.url.rsplit(":", 1)[1]
    assert [record.message for record in caplog.records] == [
        "Runtime readiness dependency is not ready (attempt 1, retrying in 0.0s): "
        f"ReadTimeout: HTTPConnectionPool(host='127.0.0.1', port={port}): Read "
        "timed out. (read timeout=0.3)"
    ]


def test_monitors_waiting_at_once_each_get_their_own_runtimes_reply():
    count = 8
    all_asked = threading.Barrier(count)

    def first(index: int):
        def reply():
            all_asked.wait(timeout=20)
            return NOT_READY

        return reply

    runtimes = [
        _Runtime([first(index), (200, {"status": "ready", "backends": index})])
        for index in range(count)
    ]
    try:
        with ThreadPoolExecutor(max_workers=count) as executor:
            replies = list(
                executor.map(
                    lambda runtime: _ready_reply(
                        runtime, timeout_seconds=30, poll_interval_seconds=0.001
                    ),
                    runtimes,
                )
            )
    finally:
        for runtime in runtimes:
            runtime.close()

    assert replies == [{"status": "ready", "backends": index} for index in range(count)]
    assert [runtime.paths for runtime in runtimes] == [
        [RUNTIME_READY_ROUTE] * 2
    ] * count
