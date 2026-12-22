"""quality_monitor_cli.main() branch dispatch + serving-loop retry contract.

Argo CronWorkflows key run success/failure off the one-shot exit codes, and
only --annotation-cycle was exercised before. These pin the --annotation-feedback
--argo-url guard, the result-driven codes (errored agents → 1), the --once
force-cycle codes (status ok → 0, else 1), and that the serving path keeps the
process alive when the monitor loop raises or returns unexpectedly.
"""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock

import httpr
import pytest

from cogniverse_agents.routing.config import (
    AutomationRulesConfig,
    DegradedSearchConfig,
    OptimizationTriggersConfig,
)
from cogniverse_runtime import quality_monitor_cli as qm
from cogniverse_runtime.quality_monitor import QualityThresholds

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _StubMonitor:
    force_result = {"status": "ok"}
    run_exc: BaseException | None = None
    run_side_effects: list = []
    run_calls = 0
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        type(self).instances.append(self)

    async def force_optimization_cycle(self):
        return type(self).force_result

    async def run(self):
        type(self).run_calls += 1
        if type(self).run_side_effects:
            effect = type(self).run_side_effects.pop(0)
            if isinstance(effect, BaseException):
                raise effect
            return effect
        if type(self).run_exc is not None:
            raise type(self).run_exc
        return None

    async def close(self):
        self.closed = True


class _StubTelemetry:
    def __init__(self):
        self.config = type("_Cfg", (), {"provider_config": {}})()


class _BreakLoop(BaseException):
    """Sentinel that forces the monitor runner to stop after a retry."""


# The tenant's golden rows the readiness probe uses when main() is not given a
# seed file; the fixture's readiness stub returns them.
READINESS_ROWS = (
    {
        "query": "ready probe",
        "expected_videos": ["v1"],
        "modality": "video",
        "set": "clips",
    },
)

# The chart's shared optimization WorkflowTemplate, which every submitted
# optimization Workflow references.
TEMPLATE = "cogniverse-optimization-runner"

# The default video profile the fixture's tenant selected.
SELECTED_PROFILE = "tenant_selected_frames"
SELECTED_PROFILES = {"video": SELECTED_PROFILE}

PROBE_ROW = {
    "query": "probe",
    "expected_videos": ["v1"],
    "modality": "video",
    "set": "clips",
}


class _StubConfigManager:
    """The deployment's config manager main() builds once: its store is where
    the monitor reads trigger holds."""

    store = object()


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setenv("TELEMETRY_OTLP_ENDPOINT", "phoenix-env:4317")
    monkeypatch.setenv("TELEMETRY_HTTP_ENDPOINT", "http://phoenix-env:6006")
    monkeypatch.setattr(qm, "_build_phoenix_provider", lambda **k: None)
    monkeypatch.setattr(qm, "_workflow_template_from_env", lambda: TEMPLATE)
    monkeypatch.setattr(
        qm,
        "_seed_golden_set_blob",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        qm,
        "_golden_rows_for_readiness",
        AsyncMock(return_value=list(READINESS_ROWS)),
    )
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda *a, **k: _StubTelemetry(),
    )
    monkeypatch.setattr(
        "cogniverse_runtime.quality_monitor.QualityMonitor", _StubMonitor
    )
    monkeypatch.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: None, raising=False
    )
    monkeypatch.setattr(qm, "_wait_for_runtime_ready", lambda **kwargs: None)
    monkeypatch.setattr(qm, "_deployment_config_manager", _StubConfigManager)
    monkeypatch.setattr(
        qm,
        "_load_automation_rules",
        lambda tenant_id, config_manager=None: AutomationRulesConfig(),
    )
    monkeypatch.setattr(
        qm,
        "_tenant_search_profiles",
        lambda tenant_id, config_manager: SELECTED_PROFILES,
    )
    _StubMonitor.force_result = {"status": "ok"}
    _StubMonitor.run_exc = None
    _StubMonitor.run_side_effects = []
    _StubMonitor.run_calls = 0
    _StubMonitor.instances = []
    return monkeypatch


JUDGE_URL = "http://cogniverse-vllm-llm-student:8000/v1"
_BASE = ["--tenant-id", "acme", "--llm-model", "gemma", "--llm-base-url", JUDGE_URL]


def _main_exit(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["quality_monitor_cli.py", *argv])
    with pytest.raises(SystemExit) as exc:
        qm.main()
    return exc.value.code


def _main_run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["quality_monitor_cli.py", *argv])
    return qm.main()


def test_annotation_feedback_without_argo_url_exits_2(patched):
    assert _main_exit(patched, [*_BASE, "--annotation-feedback"]) == 2


def test_argo_configured_without_a_workflow_template_exits_2(patched):
    """Fault contract: Argo is reachable but the chart never named the shared
    WorkflowTemplate, so every Workflow this process submits would spawn a pod
    with no per-tenant mutex, no cpu/memory requests or limits and none of the
    backend, inference or LLM endpoints. Refuse at startup instead."""
    patched.setattr(qm, "_workflow_template_from_env", lambda: None)
    code = _main_exit(
        patched, [*_BASE, "--annotation-feedback", "--argo-url", "http://argo"]
    )
    assert code == 2
    assert _StubMonitor.instances == []


def test_the_template_name_reaches_the_monitor(patched):
    """The name read at the entrypoint is the one the monitor submits with."""

    async def _ok(**kwargs):
        assert kwargs["workflow_template"] == TEMPLATE
        return {"submitted": ["routing"], "errored_agents": []}

    patched.setattr(qm, "run_annotation_feedback_cycle", _ok)
    code = _main_exit(
        patched, [*_BASE, "--annotation-feedback", "--argo-url", "http://argo"]
    )
    assert code == 0


def test_annotation_feedback_success_exits_0(patched):
    async def _ok(**kwargs):
        return {"submitted": ["routing"], "errored_agents": []}

    patched.setattr(qm, "run_annotation_feedback_cycle", _ok)
    code = _main_exit(
        patched, [*_BASE, "--annotation-feedback", "--argo-url", "http://argo"]
    )
    assert code == 0


def test_annotation_feedback_errored_agents_exits_1(patched):
    async def _err(**kwargs):
        return {"submitted": [], "errored_agents": ["routing"]}

    patched.setattr(qm, "run_annotation_feedback_cycle", _err)
    code = _main_exit(
        patched, [*_BASE, "--annotation-feedback", "--argo-url", "http://argo"]
    )
    assert code == 1


def test_the_judge_endpoint_reaches_the_monitor(patched):
    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    kwargs = _StubMonitor.instances[-1].kwargs
    assert (kwargs["llm_base_url"], kwargs["llm_model"]) == (JUDGE_URL, "gemma")


def test_a_run_without_the_judge_endpoint_exits_2_naming_the_flag(patched, capsys):
    code = _main_exit(
        patched, ["--tenant-id", "acme", "--llm-model", "gemma", "--once"]
    )

    assert code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "quality_monitor_cli.py: error: the following arguments are required: "
        "--llm-base-url"
    )
    assert _StubMonitor.instances == []


def test_once_status_ok_exits_0_and_closes(patched):
    _StubMonitor.force_result = {"status": "ok"}
    code = _main_exit(patched, [*_BASE, "--once"])
    assert code == 0
    assert _StubMonitor.instances[-1].closed is True


def test_main_waits_for_runtime_search_before_constructing_monitor(patched):
    calls = []
    expected_queries = list(READINESS_ROWS)

    def wait_for_search(**kwargs):
        calls.append(kwargs)

    patched.setattr(qm, "_wait_for_runtime_search", wait_for_search, raising=False)

    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    assert calls == [
        {
            "runtime_url": "http://localhost:28000",
            "tenant_id": "acme:acme",
            "search_profiles": SELECTED_PROFILES,
            "golden_queries": expected_queries,
            "timeout_seconds": 300.0,
            "poll_interval_seconds": 2.0,
        }
    ]
    assert _StubMonitor.instances[-1].kwargs["search_profiles"] == SELECTED_PROFILES
    assert (
        _StubMonitor.instances[-1].kwargs["trigger_hold_store"]
        is _StubConfigManager.store
    )
    assert _StubMonitor.instances[-1].kwargs["thresholds"] == QualityThresholds()


def test_the_monitor_runs_on_the_tenants_written_answer_floor(patched):
    """The floor comes from the tenant's ``automation_rules``, read through
    the config manager main() built."""
    read = []

    def rules(tenant_id, config_manager=None):
        read.append((tenant_id, config_manager))
        return AutomationRulesConfig(
            optimization_triggers=OptimizationTriggersConfig(
                cited_answer_accept_floor=0.8
            )
        )

    patched.setattr(qm, "_load_automation_rules", rules)

    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    [(tenant_id, config_manager)] = read
    assert tenant_id == "acme:acme"
    assert isinstance(config_manager, _StubConfigManager)
    assert _StubMonitor.instances[-1].kwargs["thresholds"] == QualityThresholds(
        cited_answer_accept_floor=0.8
    )


def test_the_monitor_warns_on_the_tenants_degraded_search_rules(patched):
    """The window, share threshold and request floor of the degraded-search
    warning come from the same ``automation_rules`` read as the thresholds."""
    read = []
    configured = DegradedSearchConfig(
        window_minutes=5, share_threshold=0.4, min_requests=8
    )

    def rules(tenant_id, config_manager=None):
        read.append((tenant_id, config_manager))
        return AutomationRulesConfig(degraded_search=configured)

    patched.setattr(qm, "_load_automation_rules", rules)

    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    [(tenant_id, config_manager)] = read
    assert (tenant_id, type(config_manager)) == ("acme:acme", _StubConfigManager)
    assert _StubMonitor.instances[-1].kwargs["degraded_search"] == configured


@pytest.mark.parametrize(
    "selected,unprofiled",
    [({}, "['video']"), ({"image": "acme_photos"}, "['video']")],
    ids=["no-profiles", "image-only"],
)
def test_a_tenant_without_a_profile_for_a_golden_modality_skips_the_probe(
    patched, caplog, selected, unprofiled
):
    """A golden row on a modality the tenant selected no profile for must not
    be waited on (that search can never succeed) nor searched on a profile
    of another modality."""
    calls = []
    patched.setattr(
        qm, "_tenant_search_profiles", lambda tenant_id, config_manager: selected
    )
    patched.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: calls.append(kwargs)
    )

    with caplog.at_level("WARNING", logger=qm.logger.name):
        assert _main_exit(patched, [*_BASE, "--once"]) == 0

    assert calls == []
    assert _StubMonitor.instances[-1].kwargs["search_profiles"] == selected
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == qm.logger.name and record.levelname == "WARNING"
    ] == [
        "Tenant acme:acme has no default profile selected for golden-set "
        f"modalities {unprofiled}; skipping the search readiness probe and "
        "golden-set evaluation."
    ]


@pytest.mark.parametrize(
    "backend,expected",
    [
        (
            {
                "profiles": {},
                "default_profiles": {
                    "video": {"profile": "acme_frames"},
                    "image": {"profile": "acme_photos"},
                    "audio": {"profile": "acme_sounds"},
                },
            },
            {"audio": "acme_sounds", "image": "acme_photos", "video": "acme_frames"},
        ),
        ({"profiles": {}}, {}),
    ],
)
def test_the_tenant_search_profiles_are_the_shared_resolvers_answers(
    tmp_path, monkeypatch, backend, expected
):
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"backend": backend}))
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_path))
    store = InMemoryConfigStore()
    store.initialize()

    assert (
        qm._tenant_search_profiles("acme:acme", ConfigManager(store=store)) == expected
    )


def test_main_uses_env_phoenix_url_for_monitor_and_provider(patched, monkeypatch):
    seen = {}

    def build_phoenix_provider(**kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setenv("TELEMETRY_HTTP_ENDPOINT", "http://phoenix-env:6006")
    patched.setattr(qm, "_build_phoenix_provider", build_phoenix_provider)

    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    assert seen == {
        "tenant_id": "acme:acme",
        "http_endpoint": "http://phoenix-env:6006",
        "grpc_endpoint": "phoenix-env:4317",
    }
    assert _StubMonitor.instances[-1].kwargs["phoenix_http_endpoint"] == (
        "http://phoenix-env:6006"
    )


def test_once_status_error_exits_1_and_closes(patched):
    _StubMonitor.force_result = {"status": "error", "reason": "eval failed"}
    code = _main_exit(patched, [*_BASE, "--once"])
    assert code == 1
    # close() ran in the same loop as the cycle even on the failure exit path.
    assert _StubMonitor.instances[-1].closed is True


def _silence_annotation_loop(monkeypatch):
    async def _noop_cycle(**kwargs):
        return {}

    monkeypatch.setattr(qm, "run_annotation_cycle", _noop_cycle)


def test_default_monitor_run_error_retries_and_logs(patched, caplog):
    _silence_annotation_loop(patched)
    sleep_calls = []

    def fake_sleep(delay):
        sleep_calls.append(delay)

    patched.setattr(qm.time, "sleep", fake_sleep)
    _StubMonitor.run_side_effects = [RuntimeError("boom"), _BreakLoop()]
    with caplog.at_level("ERROR"):
        with pytest.raises(_BreakLoop):
            _main_run(patched, _BASE)
    assert sleep_calls == [1.0]
    assert len(_StubMonitor.instances) == 2
    assert [instance.closed for instance in _StubMonitor.instances] == [True, True]
    assert [record.levelname for record in caplog.records] == ["ERROR"]
    assert [record.message for record in caplog.records] == [
        "Quality monitor loop crashed; retrying in 1.0s"
    ]


def test_default_monitor_return_retries_and_logs(patched, caplog):
    _silence_annotation_loop(patched)
    sleep_calls = []

    def fake_sleep(delay):
        sleep_calls.append(delay)

    patched.setattr(qm.time, "sleep", fake_sleep)
    _StubMonitor.run_side_effects = [None, _BreakLoop()]
    with caplog.at_level("ERROR"):
        with pytest.raises(_BreakLoop):
            _main_run(patched, _BASE)
    assert sleep_calls == [1.0]
    assert len(_StubMonitor.instances) == 2
    assert [instance.closed for instance in _StubMonitor.instances] == [True, True]
    assert [record.levelname for record in caplog.records] == ["ERROR"]
    assert [record.message for record in caplog.records] == [
        "Quality monitor loop returned unexpectedly; retrying in 1.0s"
    ]


def test_default_monitor_keyboard_interrupt_exits_0(patched):
    _silence_annotation_loop(patched)
    _StubMonitor.run_exc = KeyboardInterrupt()
    code = _main_exit(patched, _BASE)
    assert code == 0
    assert _StubMonitor.instances[-1].closed is True


def test_startup_dependency_retry_isolated_across_concurrent_waiters():
    waiter_count = 8
    first_attempts = threading.Barrier(waiter_count)
    thread_state = threading.local()
    attempt_count = 0
    attempt_lock = threading.Lock()
    manager = object()

    def get_manager():
        nonlocal attempt_count
        with attempt_lock:
            attempt_count += 1
        thread_attempt = getattr(thread_state, "attempt", 0) + 1
        thread_state.attempt = thread_attempt
        if thread_attempt == 1:
            first_attempts.wait(timeout=5)
            raise httpr.ConnectError("Vespa is still starting")
        return manager

    def wait_for_manager():
        return qm._wait_for_telemetry_manager(
            get_manager=get_manager,
            timeout_seconds=1,
            poll_interval_seconds=0,
        )

    with ThreadPoolExecutor(max_workers=waiter_count) as pool:
        results = list(pool.map(lambda _: wait_for_manager(), range(waiter_count)))

    assert results == [manager] * waiter_count
    assert attempt_count == waiter_count * 2


def test_startup_dependency_retries_through_config_store_outage():
    """The config store retries a transient Vespa failure itself and raises
    ConfigStoreUnavailableError once its budget is spent; the startup wait
    must keep polling through that, exactly as it does for a raw transport
    error, instead of crashing the sidecar into a restart loop."""
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

    expected_manager = object()
    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConfigStoreUnavailableError(
                "Failed to read Vespa config visit after 5 attempts over 3.756s: "
                "ConnectionError: [Errno 111] Connection refused"
            )
        return expected_manager

    manager = qm._wait_for_telemetry_manager(
        get_manager=get_manager,
        timeout_seconds=1,
        poll_interval_seconds=0,
    )

    assert manager is expected_manager
    assert attempts == 3


def test_startup_dependency_retries_past_timeout_and_logs_exact_failure_once(
    caplog,
):
    expected_manager = object()
    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpr.ConnectError("Vespa config query refused")
        return expected_manager

    with caplog.at_level("WARNING"):
        manager = qm._wait_for_telemetry_manager(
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
        "within 0.0s: ConnectError: Vespa config query refused; keeping the "
        "sidecar alive and retrying",
        "Telemetry configuration dependency is still not ready (attempt 2, "
        "retrying in 0.0s): ConnectError: Vespa config query refused",
    ]


def test_runtime_search_readiness_uses_real_request_and_exact_payload(tmp_path):
    golden = tmp_path / "golden.json"
    golden.write_text(
        '[{"query":"man lifting a barbell","expected_videos":["photo-7"],'
        '"modality":"image","set":"photos"},'
        '{"query":"second row","expected_videos":["video-7"],'
        '"modality":"video","set":"clips"}]',
        encoding="utf-8",
    )
    requests_seen = []

    class SearchHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            import json

            body = json.loads(
                self.rfile.read(int(self.headers["Content-Length"])).decode()
            )
            requests_seen.append({"path": self.path, "body": body})
            if len(requests_seen) == 1:
                payload = b'{"detail":"starting"}'
                self.send_response(503)
            elif len(requests_seen) == 2:
                payload = b'{"unexpected":[]}'
                self.send_response(200)
            else:
                payload = b'{"results":[{"source_id":"video-7","score":1.0}]}'
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = qm._wait_for_runtime_search(
            runtime_url=f"http://127.0.0.1:{server.server_port}",
            tenant_id="acme:production",
            search_profiles={"video": SELECTED_PROFILE, "image": "tenant_photos"},
            golden_dataset_path=str(golden),
            timeout_seconds=2,
            poll_interval_seconds=0.001,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    expected_request = {
        "path": "/search/",
        "body": {
            "query": "man lifting a barbell",
            "profile": "tenant_photos",
            "top_k": 1,
            "tenant_id": "acme:production",
        },
    }
    assert requests_seen == [expected_request, expected_request, expected_request]
    assert result == {"results": [{"source_id": "video-7", "score": 1.0}]}


def test_runtime_search_waiters_keep_independent_attempt_counts():
    waiter_count = 8
    first_attempts = threading.Barrier(waiter_count)
    local_state = threading.local()
    observed_attempts = []
    lock = threading.Lock()

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"results": []}

    def post(*args, **kwargs):
        attempt = getattr(local_state, "attempt", 0) + 1
        local_state.attempt = attempt
        if attempt == 1:
            first_attempts.wait(timeout=5)
            raise ConnectionError("runtime starting")
        with lock:
            observed_attempts.append(attempt)
        return Response()

    def wait():
        return qm._wait_for_runtime_search(
            runtime_url="http://runtime",
            tenant_id="acme:production",
            search_profiles={"video": SELECTED_PROFILE},
            golden_queries=[PROBE_ROW],
            timeout_seconds=2,
            poll_interval_seconds=0,
            post=post,
        )

    with ThreadPoolExecutor(max_workers=waiter_count) as pool:
        results = list(pool.map(lambda _: wait(), range(waiter_count)))

    assert results == [{"results": []}] * waiter_count
    assert observed_attempts == [2] * waiter_count


def test_runtime_search_keeps_retrying_past_startup_timeout():
    attempts = 0

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"results": [{"source_id": "video-7", "score": 1.0}]}

    def post(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"runtime not ready attempt {attempts}")
        return Response()

    observed = {}
    try:
        observed["result"] = qm._wait_for_runtime_search(
            runtime_url="http://runtime",
            tenant_id="acme:production",
            search_profiles={"video": SELECTED_PROFILE},
            golden_queries=[PROBE_ROW],
            timeout_seconds=0,
            poll_interval_seconds=0,
            post=post,
        )
    except Exception as exc:
        observed["result"] = {
            "error": type(exc).__name__,
            "message": str(exc),
        }
    observed["attempts"] = attempts

    assert observed == {
        "result": {"results": [{"source_id": "video-7", "score": 1.0}]},
        "attempts": 3,
    }


class TestConfigErrorExitsCleanly:
    """A configuration error (BACKEND_URL unset) exits 1 with a one-line
    ``Error:`` message — never a raw traceback."""

    def test_missing_backend_url_exits_with_clean_error(self):
        import os
        import subprocess

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("BACKEND_URL", "BACKEND_PORT")
        }
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "cogniverse_runtime.quality_monitor_cli",
                "--tenant-id",
                "acme:acme",
                "--llm-model",
                "test-model",
                "--llm-base-url",
                JUDGE_URL,
                "--once",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        assert result.returncode == 1
        assert "Error:" in result.stderr
        assert "BACKEND_URL" in result.stderr
        assert "Traceback" not in result.stderr


def test_one_shot_startup_dependency_fails_instead_of_retrying_forever():
    """--annotation-cycle/--annotation-feedback must exit, not hang, when the
    config store stays down.

    The CronWorkflow fires every 30 minutes. A one-shot job that retries past
    its grace window holds its CPU/memory reservation and never reports
    failure, so stuck jobs stack up until the node is exhausted.
    """
    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        raise httpr.ConnectError("Vespa config query refused")

    with pytest.raises(RuntimeError) as excinfo:
        qm._wait_for_telemetry_manager(
            get_manager=get_manager,
            timeout_seconds=0,
            poll_interval_seconds=0,
            retry_forever=False,
        )

    assert attempts == 1
    assert str(excinfo.value) == (
        "Telemetry configuration dependency was not ready after 1 attempt "
        "within 0.0s: ConnectError: Vespa config query refused"
    )
    assert isinstance(excinfo.value.__cause__, httpr.ConnectError)


@pytest.mark.asyncio
async def test_seed_golden_set_blob_promotes_the_cli_dataset_once(monkeypatch):
    rows = [
        {
            "query": "find basketball highlights",
            "expected_videos": ["v-1", "v-2"],
            "ground_truth": "basketball",
            "query_type": "question",
            "source": "tenant_upload",
            "modality": "video",
            "set": "highlights",
        }
    ]

    class _StubArtifactManager:
        def __init__(self):
            self._tenant_id = "acme:acme"
            self.load_calls = []
            self.save_calls = []
            self.activate_calls = []

        async def load_blob(self, kind, key):
            self.load_calls.append((kind, key))
            return None

        async def save_blob_versioned(
            self,
            kind,
            key,
            content,
            *,
            consumed_example_ids,
            decision,
            scored,
            score,
            base_score,
            candidate_score,
        ):
            self.save_calls.append(
                {
                    "kind": kind,
                    "key": key,
                    "content": content,
                    "consumed_example_ids": list(consumed_example_ids),
                    "decision": decision,
                    "scored": scored,
                    "score": score,
                    "base_score": base_score,
                    "candidate_score": candidate_score,
                }
            )
            return "dataset-1", 1

        async def activate_version(self, kind, key, version):
            self.activate_calls.append((kind, key, version))
            return {"active": {"version": version}}

    class _StubProvider:
        datasets = object()

    class _StubTelemetryManager:
        def get_provider(self, tenant_id):
            self.tenant_id = tenant_id
            return _StubProvider()

    stub_artifact_manager = _StubArtifactManager()
    monkeypatch.setattr(
        "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
        lambda *args, **kwargs: stub_artifact_manager,
    )

    seeded = await qm._seed_golden_set_blob(
        telemetry_manager=_StubTelemetryManager(),
        tenant_id="acme",
        golden_queries=rows,
    )

    assert seeded is True
    assert stub_artifact_manager.load_calls == [("config", "golden_set_ground_truth")]
    assert stub_artifact_manager.save_calls == [
        {
            "kind": "config",
            "key": "golden_set_ground_truth",
            "content": json.dumps(rows, separators=(",", ":")),
            "consumed_example_ids": ["quality_monitor_cli:golden_dataset_path"],
            "decision": "promote",
            "scored": False,
            "score": None,
            "base_score": None,
            "candidate_score": None,
        }
    ]
    assert stub_artifact_manager.activate_calls == [
        ("config", "golden_set_ground_truth", 1)
    ]


def test_golden_dataset_path_seeds_the_blob_and_probes_with_the_file_rows(
    patched, tmp_path
):
    rows = [
        {
            "query": "man lifting barbell",
            "expected_videos": ["v_-HpCLXdtcas"],
            "modality": "video",
            "set": "clips",
        }
    ]
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(rows))
    seed = AsyncMock(return_value=True)
    patched.setattr(qm, "_seed_golden_set_blob", seed)
    probes: list[dict] = []
    patched.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: probes.append(kwargs)
    )

    assert (
        _main_exit(patched, [*_BASE, "--golden-dataset-path", str(golden), "--once"])
        == 0
    )

    assert seed.await_count == 1
    assert seed.await_args.kwargs["tenant_id"] == "acme:acme"
    assert seed.await_args.kwargs["golden_queries"] == rows
    assert [p["golden_queries"] for p in probes] == [rows]


def test_a_seed_file_row_without_a_modality_stops_startup_naming_the_row(
    patched, tmp_path
):
    """With a golden set already stored the seed file is not uploaded, yet
    its rows still drive the readiness probe: an invalid row must stop
    startup with its index named, before any probe or monitor."""
    rows = [
        {
            "query": "harbour photo",
            "expected_videos": ["p1"],
            "modality": "image",
            "set": "photos",
        },
        {"query": "no modality", "expected_videos": ["v1"], "set": "clips"},
    ]
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(rows))
    patched.setattr(qm, "_seed_golden_set_blob", AsyncMock(return_value=False))
    probes: list[dict] = []
    patched.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: probes.append(kwargs)
    )

    with pytest.raises(ValueError) as caught:
        _main_run(patched, [*_BASE, "--golden-dataset-path", str(golden), "--once"])

    assert str(caught.value) == (
        "golden_set_ground_truth row 2 needs a non-empty 'modality' string, got None"
    )
    assert (probes, _StubMonitor.instances) == ([], [])


def test_without_a_seed_path_readiness_uses_the_tenant_blob_rows(patched):
    seed = AsyncMock(return_value=True)
    patched.setattr(qm, "_seed_golden_set_blob", seed)
    blob_rows = [
        {
            "query": "blob query",
            "expected_videos": ["v9"],
            "modality": "video",
            "set": "clips",
        }
    ]
    patched.setattr(qm, "_golden_rows_for_readiness", AsyncMock(return_value=blob_rows))
    probes: list[dict] = []
    patched.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: probes.append(kwargs)
    )

    assert _main_exit(patched, [*_BASE, "--once"]) == 0

    assert seed.await_count == 0
    assert [p["golden_queries"] for p in probes] == [blob_rows]


def test_without_a_seed_path_or_a_golden_set_the_probe_is_skipped_with_a_warning(
    patched, caplog
):
    seed = AsyncMock(return_value=True)
    patched.setattr(qm, "_seed_golden_set_blob", seed)
    patched.setattr(qm, "_golden_rows_for_readiness", AsyncMock(return_value=None))
    probes: list[dict] = []
    patched.setattr(
        qm, "_wait_for_runtime_search", lambda **kwargs: probes.append(kwargs)
    )

    with caplog.at_level("WARNING", logger=qm.logger.name):
        assert _main_exit(patched, [*_BASE, "--once"]) == 0

    assert seed.await_count == 0
    assert probes == []
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [
        "No golden set for tenant acme:acme; skipping the search readiness probe. "
        "Upload one via PUT /admin/tenants/{tenant_id}/golden_set_ground_truth."
    ]


def _startup_waits(patched) -> list:
    """Record each startup wait main() makes on the runtime, with how many
    monitors had been built when it was made."""
    waits: list = []
    for name in ("ready", "search"):
        patched.setattr(
            qm,
            f"_wait_for_runtime_{name}",
            lambda name=name, **kwargs: waits.append(
                (name, len(_StubMonitor.instances), kwargs)
            ),
        )
    return waits


def test_the_monitor_waits_for_the_runtime_to_be_ready_before_it_searches(patched):
    waits = _startup_waits(patched)
    built = len(_StubMonitor.instances)

    assert _main_exit(patched, [*_BASE, "--once"]) == 0

    assert waits == [
        (
            "ready",
            built,
            {
                "runtime_url": "http://localhost:28000",
                "timeout_seconds": 300.0,
                "poll_interval_seconds": 2.0,
            },
        ),
        (
            "search",
            built,
            {
                "runtime_url": "http://localhost:28000",
                "tenant_id": "acme:acme",
                "search_profiles": SELECTED_PROFILES,
                "golden_queries": list(READINESS_ROWS),
                "timeout_seconds": 300.0,
                "poll_interval_seconds": 2.0,
            },
        ),
    ]
    assert len(_StubMonitor.instances) == built + 1


def test_without_a_golden_set_the_monitor_still_waits_for_the_runtime(patched):
    patched.setattr(qm, "_golden_rows_for_readiness", AsyncMock(return_value=None))
    waits = _startup_waits(patched)
    built = len(_StubMonitor.instances)

    assert (
        _main_exit(
            patched,
            [
                *_BASE,
                "--once",
                "--runtime-url",
                "http://runtime:8000",
                "--startup-timeout",
                "45",
                "--startup-poll-interval",
                "0.5",
            ],
        )
        == 0
    )

    assert waits == [
        (
            "ready",
            built,
            {
                "runtime_url": "http://runtime:8000",
                "timeout_seconds": 45.0,
                "poll_interval_seconds": 0.5,
            },
        )
    ]
    assert len(_StubMonitor.instances) == built + 1


def test_a_one_shot_annotation_run_does_not_wait_for_the_runtime(patched):
    waits = _startup_waits(patched)

    assert _main_exit(patched, [*_BASE, "--annotation-feedback"]) == 2

    assert waits == []


def test_the_teacher_comparison_is_off_unless_asked_for(patched):
    assert _main_exit(patched, [*_BASE, "--once"]) == 0
    assert _StubMonitor.instances[-1].kwargs["answer_teacher"] is None


def test_asked_for_the_monitor_gets_the_tenants_teacher(patched):
    asked = []

    def teacher(tenant_id, config_manager):
        asked.append((tenant_id, type(config_manager)))
        return "the tenant's teacher"

    patched.setattr(qm, "_answer_teacher", teacher)

    assert (
        _main_exit(patched, [*_BASE, "--once", "--compare-answers-with-teacher"]) == 0
    )
    assert asked == [("acme:acme", _StubConfigManager)]
    assert _StubMonitor.instances[-1].kwargs["answer_teacher"] == "the tenant's teacher"


class TestTheTenantsTeacher:
    """``_answer_teacher`` against a served teacher endpoint."""

    @staticmethod
    def _published(tmp_path, monkeypatch, api_base: str):
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.llm_config import _load_config
        from tests.utils.memory_store import InMemoryConfigStore

        config = _load_config()
        config["llm_config"]["teacher"] = {
            **config["llm_config"]["teacher"],
            "model": "openai/stub-teacher",
            "api_base": api_base,
            "max_tokens": 64,
            "num_retries": 0,
        }
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
        return ConfigManager(store=InMemoryConfigStore())

    def test_it_builds_the_lm_of_the_teacher_endpoint_the_tenant_configures(
        self, tmp_path, monkeypatch
    ):
        from tests.utils.llm_endpoint_stub import serve_llm_endpoint

        stub = serve_llm_endpoint(
            model="stub-teacher", context_window=8192, reply=lambda body: "pong"
        )
        try:
            build = qm._answer_teacher(
                "acme:acme", self._published(tmp_path, monkeypatch, stub.api_base)
            )
            replies = build()(messages=[{"role": "user", "content": "ping"}])
        finally:
            stub.close()

        assert replies == ["pong"]
        assert [
            (body["model"], body["messages"])
            for body in stub.posted("/v1/chat/completions")
        ] == [("stub-teacher", [{"role": "user", "content": "ping"}])]

    def test_a_teacher_that_is_not_serving_is_refused_when_it_is_built(
        self, tmp_path, monkeypatch
    ):
        api_base = "http://127.0.0.1:9/v1"
        build = qm._answer_teacher(
            "acme:acme", self._published(tmp_path, monkeypatch, api_base)
        )

        with pytest.raises(RuntimeError) as raised:
            build()

        assert str(raised.value) == (
            f"LLM teacher endpoint {api_base} is unreachable; DSPy bootstrap "
            "requires it to generate demonstrations. Enable "
            "inference.vllm_llm_teacher and wait for the pod to report ready."
        )


class TestTheDegradedSearchRulesFromConfig:
    @staticmethod
    def _published(tmp_path, monkeypatch, rules: dict):
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.memory_store import InMemoryConfigStore

        path = tmp_path / "config.json"
        path.write_text(json.dumps({"automation_rules": rules}))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
        return ConfigManager(store=InMemoryConfigStore())

    def test_the_published_rules_reach_the_monitor_config(self, tmp_path, monkeypatch):
        manager = self._published(
            tmp_path,
            monkeypatch,
            {
                "degraded_search": {
                    "window_minutes": 5,
                    "share_threshold": 0.4,
                    "min_requests": 8,
                }
            },
        )

        assert qm._load_automation_rules(
            "acme:acme", manager
        ).degraded_search == DegradedSearchConfig(
            window_minutes=5, share_threshold=0.4, min_requests=8
        )

    def test_a_config_that_names_no_rules_runs_on_the_defaults(
        self, tmp_path, monkeypatch
    ):
        manager = self._published(tmp_path, monkeypatch, {})

        assert qm._load_automation_rules(
            "acme:acme", manager
        ).degraded_search.model_dump() == {
            "window_minutes": 15,
            "share_threshold": 0.25,
            "min_requests": 20,
        }

    @pytest.mark.parametrize(
        "field, value",
        [
            ("window_minutes", 0),
            ("share_threshold", 0.0),
            ("share_threshold", 1.01),
            ("min_requests", 0),
        ],
    )
    def test_a_value_outside_its_range_is_refused(self, field, value):
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as raised:
            DegradedSearchConfig(**{field: value})

        assert [error["loc"] for error in raised.value.errors()] == [(field,)]


class TestTheWrittenAnswerFloorFromConfig:
    @staticmethod
    def _published(tmp_path, monkeypatch, triggers: dict):
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.memory_store import InMemoryConfigStore

        path = tmp_path / "config.json"
        path.write_text(
            json.dumps({"automation_rules": {"optimization_triggers": triggers}})
        )
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
        return ConfigManager(store=InMemoryConfigStore())

    def test_the_published_floor_reaches_the_thresholds(self, tmp_path, monkeypatch):
        manager = self._published(
            tmp_path, monkeypatch, {"cited_answer_accept_floor": 0.8}
        )

        assert qm._quality_thresholds(
            qm._load_automation_rules("acme:acme", manager)
        ) == QualityThresholds(cited_answer_accept_floor=0.8)

    def test_a_config_that_names_no_floor_runs_on_the_default(
        self, tmp_path, monkeypatch
    ):
        manager = self._published(tmp_path, monkeypatch, {})

        assert qm._quality_thresholds(
            qm._load_automation_rules("acme:acme", manager)
        ) == QualityThresholds(cited_answer_accept_floor=0.95)

    @pytest.mark.parametrize("floor", [0.0, -0.1, 1.01])
    def test_a_floor_outside_its_range_is_refused(self, floor):
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as raised:
            OptimizationTriggersConfig(cited_answer_accept_floor=floor)

        assert [error["loc"] for error in raised.value.errors()] == [
            ("cited_answer_accept_floor",)
        ]
