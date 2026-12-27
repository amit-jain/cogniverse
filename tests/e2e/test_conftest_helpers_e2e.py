"""Smoke test for the shared e2e conftest plumbing.

Verifies that the additions in tests/e2e/conftest.py for the knowledge-system
e2e coverage work end-to-end:
  - the 9 new tenant prefixes are registered for session-end cleanup,
  - unique_id() produces the expected shape,
  - the session-scoped Phoenix client is constructed once and reused,
  - the wait_for_span helper raises with context when Phoenix reads fail.

All later phase tests assume these helpers behave as asserted here, so a
failure here is a load-bearing failure for the whole e2e knowledge-system
work.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import json
import subprocess
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import cogniverse_cli.images as images_mod
import pytest
import yaml
from cogniverse_cli.config import (
    LLM_SERVING_LOCAL,
    LLM_SERVING_MODAL,
    get_llm_serving_values_file,
)
from PIL import Image

import tests.e2e.conftest as e2e_conftest
from cogniverse_foundation.config.unified_config import ROUTER_TIERS
from tests.e2e import cluster, inference
from tests.e2e.conftest import _TEST_TENANT_PREFIXES
from tests.e2e.cron_guard import SESSION_TRIGGER_HOLD_SECONDS, session_trigger_holder
from tests.e2e.span_capture import wait_for_span
from tests.e2e.tenants import unique_id
from tests.e2e.test_api_e2e import IMAGE_PROFILE, PROFILE


@pytest.fixture(scope="module", autouse=True)
def e2e_stack():
    yield


_NEW_PREFIXES = (
    "know_",
    "prov_",
    "confl_",
    "trust_",
    "fed_",
    "rlm_",
    "opt_",
    "sbx_",
    "kagent_",
    "cron_e2e_org_",
    "boot_",
    "canonsmoke_",
    "canontest_",
    "smk_",
    "smk2_",
    "mschema_",
    "teardown_",
    "prode2epipe_",
)

# The pre-existing prefixes the conftest had before this change. Recorded
# here so the registry assertion catches any accidental removal of an
# existing prefix during merges.
_LEGACY_PREFIXES = (
    "graph_e2e_",
    "iso_",
    "mix_",
    "rev_",
    "sch_",
    "load_",
    "del_",
    "conc_",
    "both_",
    "apiorg_",
    "apinorm_",  # canonicalization round-trip test in test_api_e2e.py
    "search_e2e_",
    "ingest_e2e_",
)


_E2E_SANDBOX_GATEWAY_ENDPOINT = "https://host.docker.internal:28080"
_E2E_SANDBOX_HOST_GATEWAY_IP = "172.18.0.1"


def _expected_e2e_sandbox_overrides() -> dict[str, str]:
    overrides = {
        f"inference.{service}.enabled": "true"
        for service in sorted(inference._E2E_ENABLED_INFERENCE_SERVICES)
    }
    overrides.update(
        {
            "runtime.sandbox.enabled": "true",
            "runtime.sandbox.inCluster.enabled": "false",
            "runtime.sandbox.gatewayEndpoint": _E2E_SANDBOX_GATEWAY_ENDPOINT,
            "runtime.sandbox.hostGatewayIP": _E2E_SANDBOX_HOST_GATEWAY_IP,
            "phoenix.uiUrl": "http://localhost:33006",
            "messaging.enabled": "true",
        }
    )
    for service in (
        "vllm_llm_teacher",
        "vllm_omni_embed",
        "vllm_llm_student",
        "vllm_asr",
    ):
        overrides[f"inference.{service}.livenessProbe.initialDelaySeconds"] = "1200"
        overrides[f"inference.{service}.livenessProbe.failureThreshold"] = "60"
    return overrides


def _stack_request() -> SimpleNamespace:
    """The ``request`` surface ``e2e_stack`` uses: an empty session item list and
    ``addfinalizer``, which the fixture calls to release the run lock."""
    request = SimpleNamespace(session=SimpleNamespace(items=[]), finalizers=[])
    request.addfinalizer = request.finalizers.append
    return request


_REAL_SUBPROCESS_RUN = subprocess.run
_CLUSTER_CLIS = frozenset({"kubectl", "helm", "k3d", "docker"})


def _stub_stack_boundaries(
    monkeypatch, *, modal_warmed: bool = False
) -> dict[str, list]:
    """Record the boundaries ``e2e_stack`` crosses after the cluster decision:
    the run lock, the GPU-residency reclaim, the quality-trigger hold, the
    Modal chat-model warm, and the two corpus ingests. The cluster-decision
    helpers are stubbed per scenario by the caller. ``modal_warmed`` is what
    the warm reports. Unless the caller already answers ``subprocess.run``, a
    cluster CLI that reaches it fails the test instead of touching the live
    cluster."""
    from tests.e2e import run_lock

    calls: dict[str, list] = {
        "acquire": [],
        "release": [],
        "residency": [],
        "hold_triggers": [],
        "release_triggers": [],
        "modal_warm": [],
        "ingest_documents": [],
        "ingest_evaluation_corpus": [],
    }
    if subprocess.run is _REAL_SUBPROCESS_RUN:

        def refuse_cluster_cli(cmd, *args, **kwargs):
            if cmd and Path(str(cmd[0])).name in _CLUSTER_CLIS:
                raise AssertionError(f"e2e_stack reached a live cluster: {cmd}")
            return _REAL_SUBPROCESS_RUN(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", refuse_cluster_cli)
    monkeypatch.setattr(
        e2e_conftest,
        "hold_quality_triggers",
        lambda holder, seconds: calls["hold_triggers"].append((holder, seconds)),
    )
    monkeypatch.setattr(
        e2e_conftest,
        "release_quality_triggers",
        lambda holder: calls["release_triggers"].append(holder),
    )
    monkeypatch.setattr(
        e2e_conftest,
        "_warm_modal_chat_models",
        lambda: calls["modal_warm"].append(True) or modal_warmed,
    )
    # The orphan-schema preflight posts to the live runtime; these drive the
    # stack's control flow, so it must not depend on a runtime being up.
    monkeypatch.setattr(e2e_conftest, "_reconcile_orphan_schemas", lambda: None)
    monkeypatch.setattr(
        run_lock, "acquire", lambda path: calls["acquire"].append(path) or True
    )
    monkeypatch.setattr(run_lock, "release", lambda path: calls["release"].append(path))
    monkeypatch.setattr(
        run_lock, "ensure_e2e_gpu_residency", lambda: calls["residency"].append(True)
    )
    monkeypatch.setattr(
        e2e_conftest,
        "_ingest_sample_documents",
        lambda: calls["ingest_documents"].append(True),
    )
    monkeypatch.setattr(
        e2e_conftest,
        "_ingest_evaluation_text_corpus",
        lambda: calls["ingest_evaluation_corpus"].append(True),
    )
    return calls


def _collection_item(path: Path, test_name: str, fixturenames: tuple[str, ...]):
    return SimpleNamespace(
        fspath=path,
        fixturenames=fixturenames,
        nodeid=f"{path.as_posix()}::{test_name}",
        # An unmarked item: the hook asks every item for its teacher marker.
        get_closest_marker=lambda name: None,
    )


def _collection_config():
    return SimpleNamespace(
        option=SimpleNamespace(markexpr=""),
        pluginmanager=SimpleNamespace(get_plugin=lambda name: None),
        hook=SimpleNamespace(pytest_deselected=lambda items: None),
    )


def _run_collection_ordering(monkeypatch, items: list) -> None:
    monkeypatch.setattr(e2e_conftest, "_modal_inference_deselections", lambda *_: [])
    monkeypatch.setattr(
        e2e_conftest, "_telegram_real_flow_deselections", lambda *_: ([], None)
    )
    e2e_conftest.pytest_collection_modifyitems(_collection_config(), items)


def _browser_using_e2e_tests() -> list[tuple[Path, str, tuple[str, ...]]]:
    browser_tests: list[tuple[Path, str, tuple[str, ...]]] = []
    for path in sorted(Path(__file__).resolve().parent.glob("test_*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            fixture_names = [
                arg.arg
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            ]
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                func = decorator.func
                if not (isinstance(func, ast.Attribute) and func.attr == "usefixtures"):
                    continue
                for arg in decorator.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        fixture_names.append(arg.value)
            browser_fixtures = tuple(
                name for name in fixture_names if name in e2e_conftest._BROWSER_FIXTURES
            )
            if browser_fixtures:
                browser_tests.append((path, node.name, browser_fixtures))
    return browser_tests


class TestTheSeededTenantIsDerivedFromTheChart:
    """The tenant the session seeds is the one the k3s overlay's quality
    monitor runs against, read from that overlay rather than restated."""

    def test_tenant_id_is_the_k3s_quality_monitor_tenant(self):
        overlay = yaml.safe_load(cluster.K3S_VALUES.read_text())
        chart_tenant = overlay["runtime"]["qualityMonitor"]["tenantId"]
        assert e2e_conftest.TENANT_ID == chart_tenant
        assert cluster.seeded_tenant_id() == chart_tenant
        assert e2e_conftest.SEEDED_TENANT_TIER in ROUTER_TIERS

    def test_the_value_is_read_not_remembered(self, tmp_path):
        other = tmp_path / "values.yaml"
        other.write_text(
            yaml.safe_dump(
                {"runtime": {"qualityMonitor": {"tenantId": "other_org:staging"}}}
            )
        )
        assert cluster.seeded_tenant_id(other) == "other_org:staging"

    def test_an_overlay_naming_no_tenant_is_refused(self, tmp_path):
        blank = tmp_path / "values.yaml"
        blank.write_text(
            yaml.safe_dump({"runtime": {"qualityMonitor": {"tenantId": ""}}})
        )
        with pytest.raises(ValueError, match="runtime.qualityMonitor.tenantId"):
            cluster.seeded_tenant_id(blank)


class TestCollectionOrdering:
    """Collection order keeps browser tests after non-browser tests."""

    def test_browser_item_from_any_module_sorts_last(self, monkeypatch):
        items = [
            _collection_item(
                Path("tests/e2e/test_multiprofile_and_isolation_e2e.py"),
                "test_ingestion_tab_shows_profile_options",
                ("page",),
            ),
            _collection_item(
                Path("tests/e2e/test_deep_synthesis_workflow_e2e.py"),
                "test_run_after_quota_exhausted_returns_flag",
                (),
            ),
            _collection_item(
                Path("tests/e2e/test_api_e2e.py"),
                "test_list_profiles_shows_deployed",
                (),
            ),
        ]

        _run_collection_ordering(monkeypatch, items)

        assert [item.nodeid for item in items] == [
            "tests/e2e/test_deep_synthesis_workflow_e2e.py::"
            "test_run_after_quota_exhausted_returns_flag",
            "tests/e2e/test_api_e2e.py::test_list_profiles_shows_deployed",
            "tests/e2e/test_multiprofile_and_isolation_e2e.py::"
            "test_ingestion_tab_shows_profile_options",
        ]

    def test_every_browser_e2e_test_is_sorted_last(self, monkeypatch):
        browser_tests = _browser_using_e2e_tests()
        assert browser_tests, "expected at least one browser-using e2e test"

        for path, test_name, fixturenames in browser_tests:
            browser_item = _collection_item(path, test_name, fixturenames)
            non_browser_item = _collection_item(
                Path("tests/e2e/test_deep_synthesis_workflow_e2e.py"),
                "test_run_after_quota_exhausted_returns_flag",
                (),
            )
            items = [browser_item, non_browser_item]
            _run_collection_ordering(monkeypatch, items)

            assert items[-1].nodeid == browser_item.nodeid, browser_item.nodeid


def _register_gateway(root: Path, name: str, port: int) -> None:
    gateway = root / "gateways" / name
    gateway.mkdir(parents=True)
    (gateway / "metadata.json").write_text(
        json.dumps(
            {
                "name": name,
                "gateway_endpoint": f"https://127.0.0.1:{port}",
                "is_remote": False,
                "gateway_port": port,
            }
        )
    )


def _openshell_home(monkeypatch, tmp_path: Path, *, active: str | None) -> Path:
    """A HOME whose OpenShell config registers the e2e gateway (``openshell``
    on 28080) and a test gateway (``cogniverse-test-gw`` on 19090)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENSHELL_GATEWAY_HOST_PORT", raising=False)
    root = tmp_path / ".config" / "openshell"
    _register_gateway(root, "openshell", 28080)
    _register_gateway(root, "cogniverse-test-gw", 19090)
    if active is not None:
        (root / "active_gateway").write_text(active)
    return root


class TestE2EDeploymentOverrides:
    """The e2e Helm overrides wire the host-mode sandbox from live sources: the
    active gateway's own port and the k3d network's gateway IP."""

    @pytest.mark.parametrize("llm_serving", ["local", "modal"])
    def test_overrides_derive_endpoint_and_host_ip(
        self, monkeypatch, tmp_path, llm_serving
    ):
        monkeypatch.setenv("COGNIVERSE_LLM_SERVING", llm_serving)
        _openshell_home(monkeypatch, tmp_path, active="openshell")
        commands: list[list[str]] = []

        def fake_run(command, **kwargs):
            commands.append(command)
            return SimpleNamespace(returncode=0, stdout="172.18.0.1\n", stderr="")

        monkeypatch.setattr(e2e_conftest.subprocess, "run", fake_run)

        assert e2e_conftest._e2e_deployment_overrides() == (
            _expected_e2e_sandbox_overrides()
        )
        assert commands == [
            [
                "docker",
                "network",
                "inspect",
                "k3d-cogniverse-e2e",
                "-f",
                "{{range .IPAM.Config}}{{.Gateway}}{{end}}",
            ]
        ]

    def test_missing_network_gateway_is_an_error(self, monkeypatch, tmp_path):
        monkeypatch.setenv("COGNIVERSE_LLM_SERVING", "local")
        _openshell_home(monkeypatch, tmp_path, active="openshell")
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda command, **kwargs: SimpleNamespace(
                returncode=1, stdout="", stderr="no such network"
            ),
        )
        with pytest.raises(
            RuntimeError, match="docker network gateway inspection failed"
        ):
            e2e_conftest._e2e_deployment_overrides()

    def test_a_test_gateway_left_active_is_never_deployed(self, monkeypatch, tmp_path):
        """A private test gateway left active on the host must not become the
        cluster's sandbox endpoint."""
        monkeypatch.setenv("COGNIVERSE_LLM_SERVING", "local")
        _openshell_home(monkeypatch, tmp_path, active="cogniverse-test-gw")
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda command, **kwargs: SimpleNamespace(
                returncode=0, stdout="172.18.0.1\n", stderr=""
            ),
        )

        with pytest.raises(inference.E2EGatewayError) as caught:
            e2e_conftest._e2e_deployment_overrides()

        assert str(caught.value) == (
            "the active OpenShell gateway is 'cogniverse-test-gw', not the e2e "
            "gateway 'openshell'; refusing to deploy another gateway into the "
            "cluster. Select it with `openshell gateway select openshell`."
        )


class TestE2EGatewayMetadata:
    """The e2e stack's gateway is resolved by name and must be the active one."""

    def test_the_active_e2e_gateway_is_returned(self, monkeypatch, tmp_path):
        root = _openshell_home(monkeypatch, tmp_path, active="openshell")

        assert inference.e2e_gateway_metadata(root) == {
            "name": "openshell",
            "gateway_endpoint": "https://127.0.0.1:28080",
            "is_remote": False,
            "gateway_port": 28080,
        }

    def test_no_active_gateway_is_refused(self, monkeypatch, tmp_path):
        root = _openshell_home(monkeypatch, tmp_path, active=None)

        with pytest.raises(inference.E2EGatewayError) as caught:
            inference.e2e_gateway_metadata(root)

        assert str(caught.value).startswith(
            "the active OpenShell gateway is None, not the e2e gateway 'openshell'"
        )

    def test_an_unregistered_e2e_gateway_is_refused(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("OPENSHELL_GATEWAY_HOST_PORT", raising=False)
        root = tmp_path / ".config" / "openshell"
        _register_gateway(root, "cogniverse-test-gw", 19090)
        (root / "active_gateway").write_text("cogniverse-test-gw")

        with pytest.raises(inference.E2EGatewayError) as caught:
            inference.e2e_gateway_metadata(root)

        assert str(caught.value) == (
            "the e2e OpenShell gateway 'openshell' is not registered "
            f"({root / 'gateways' / 'openshell' / 'metadata.json'} is missing); "
            "the active gateway is 'cogniverse-test-gw'. Start it with "
            "`openshell gateway start --port 28080`."
        )

    def test_an_e2e_gateway_on_another_port_is_refused(self, monkeypatch, tmp_path):
        root = _openshell_home(monkeypatch, tmp_path, active="openshell")
        monkeypatch.setenv("OPENSHELL_GATEWAY_HOST_PORT", "29999")

        with pytest.raises(
            inference.E2EGatewayError, match="expected 'openshell' on 29999"
        ):
            inference.e2e_gateway_metadata(root)


def _expected_e2e_deployment_set_overrides() -> dict[str, str]:
    return {
        "argo-workflows.crds.install": "false",
        "runtime.backend": "rocm",
        "devMode.enabled": "false",
        **_expected_e2e_sandbox_overrides(),
    }


def _expected_e2e_image_tags(backend: str = "rocm") -> tuple[str, ...]:
    return (
        f"cogniverse/runtime-{backend}:0.1.dev3019-g51f8bee27",
        "cogniverse/gliner:0.1.dev2988-gbf5b73d11",
    )


def _expected_e2e_chart_digest() -> str:
    return "sha256:4e803bfbbc1fca29d55c61abe0e1d722b4ddbbd9e0df645abbd5c57a5d96f5c4"


def _seeded_values_files(llm_serving: str) -> tuple[str, ...]:
    """Overlays the seeded repo deploys with, per LLM serving mode."""
    return {
        LLM_SERVING_LOCAL: (
            "charts/cogniverse/values.k3s.yaml",
            "charts/cogniverse/values.rocm.yaml",
        ),
        LLM_SERVING_MODAL: (
            "charts/cogniverse/values.k3s.yaml",
            "charts/cogniverse/values.rocm.yaml",
            "charts/cogniverse/values.modal-llm.yaml",
        ),
    }[llm_serving]


def _modal_release_values_json() -> str:
    """``helm get values -o json`` of an installed release serving from Modal."""
    overlay = yaml.safe_load(get_llm_serving_values_file(LLM_SERVING_MODAL).read_text())
    api_base = overlay["runtime"]["primaryLLM"]["apiBase"]
    return json.dumps({"runtime": {"primaryLLM": {"apiBase": api_base}}})


_HELM_GET_VALUES = [
    "helm",
    "get",
    "values",
    "cogniverse",
    "-n",
    "cogniverse",
    "-o",
    "json",
]

# (COGNIVERSE_LLM_SERVING, resolved mode, helm reads per identity). The
# stubbed release always serves from Modal, so env=local can only resolve
# modal by consulting it.
_LLM_SERVING_CASES = [
    pytest.param(None, LLM_SERVING_MODAL, 1, id="derived-from-release"),
    pytest.param(LLM_SERVING_MODAL, LLM_SERVING_MODAL, 0, id="env-modal"),
    pytest.param(LLM_SERVING_LOCAL, LLM_SERVING_LOCAL, 0, id="env-local"),
]


def _set_llm_serving_env(monkeypatch, llm_serving: str | None) -> None:
    if llm_serving is None:
        monkeypatch.delenv("COGNIVERSE_LLM_SERVING", raising=False)
    else:
        monkeypatch.setenv("COGNIVERSE_LLM_SERVING", llm_serving)


def test_event_loop_reset_does_not_warn_when_no_loop_is_attached():
    previous_policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

    try:
        reset = e2e_conftest._reset_event_loop_state_before_each_test.__wrapped__(
            SimpleNamespace(node=SimpleNamespace(nodeid="drive_reset_fixture"))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            next(reset)
        reset.close()
    finally:
        asyncio.set_event_loop_policy(previous_policy)


def _drive_reset_fixture(*, fixturenames: tuple[str, ...] = ()) -> None:
    """Run the autouse reset fixture's setup phase on this thread."""
    reset = e2e_conftest._reset_event_loop_state_before_each_test.__wrapped__(
        SimpleNamespace(
            node=SimpleNamespace(nodeid="drive_reset_fixture"),
            fixturenames=fixturenames,
        )
    )
    next(reset)
    reset.close()


def _drive_reset_fixture_cycle(*, fixturenames: tuple[str, ...] = ()) -> None:
    """Run the reset fixture's setup AND teardown phases on this thread.

    ``_drive_reset_fixture`` closes the generator at the yield, so anything the
    fixture does after it never executes. The loop cache is written in that
    teardown half, so it needs the full cycle.
    """
    reset = e2e_conftest._reset_event_loop_state_before_each_test.__wrapped__(
        SimpleNamespace(
            node=SimpleNamespace(nodeid="drive_reset_fixture"),
            fixturenames=fixturenames,
        )
    )
    next(reset)
    try:
        next(reset)
    except StopIteration:
        pass


class TestE2EClusterStateAction:
    """A stale cluster is repaired, never deleted; only real faults abort."""

    def test_every_cluster_state_maps_to_its_action(self):
        assert {
            state: e2e_conftest._e2e_action_for_cluster_state(state)
            for state in ("reusable", "absent", "stale", "unhealthy", "stopped")
        } == {
            "reusable": "reuse",
            "absent": "deploy",
            "stale": "deploy",
            "unhealthy": "fail",
            "stopped": "fail",
        }

    def test_stale_deploys_rather_than_demanding_a_delete(self):
        """Deleting a stale cluster costs every seeded corpus.

        deploy_stack rebuilds only changed images and helm upgrades an existing
        release, so repairing in place preserves the data.
        """
        assert e2e_conftest._e2e_action_for_cluster_state("stale") == "deploy"


class TestEventLoopStateReset:
    """Pure asyncio-state contract; needs no cluster."""

    @pytest.fixture(scope="class", autouse=True)
    def e2e_stack(self):
        yield

    def test_reset_clears_stale_running_loop_thread_local(self):
        """A leaked *running-loop* thread-local must be cleared by the reset.

        ``asyncio.set_event_loop(None)`` only clears the policy current-loop slot
        read by ``get_event_loop()``. ``Runner.run()`` instead checks
        ``events._get_running_loop()``, a separate thread-local. A leaker that
        leaves that set makes every later pytest-asyncio test die with
        ``RuntimeError: Runner.run() cannot be called from a running event loop``
        before its body runs.
        """
        stale = asyncio.new_event_loop()
        stale.close()
        asyncio.events._set_running_loop(stale)
        try:
            assert asyncio.events._get_running_loop() is stale

            with pytest.warns(RuntimeWarning) as caught:
                _drive_reset_fixture()

            leaker = e2e_conftest._LAST_FINISHED_TEST or "session setup"
            assert [str(w.message) for w in caught] == [
                f"Detached a leaked running event loop {stale!r} left by "
                f"{leaker}; that test must unwind the loop it started"
            ]
            assert asyncio.events._get_running_loop() is None, (
                "reset must detach a stale running-loop thread-local; "
                "pytest-asyncio Runner.run() reads exactly this slot"
            )

            with asyncio.Runner() as runner:
                assert runner.run(asyncio.sleep(0, result="ran")) == "ran"
        finally:
            asyncio.events._set_running_loop(None)

    def test_reset_clears_a_leaked_loop_that_still_reports_running(self):
        """A runner that never unwound leaves the running-loop slot pointing at a
        loop whose ``_thread_id`` was never reset (``run_forever``'s ``finally``
        clears both together), so ``is_running()`` stays True although nothing
        executes on it. That is the leak that breaks the next pytest-asyncio
        test; it must be cleared and the leaker named."""
        import threading

        leaked = asyncio.new_event_loop()
        leaked._thread_id = threading.get_ident()
        asyncio.events._set_running_loop(leaked)
        try:
            assert asyncio.events._get_running_loop() is leaked
            assert leaked.is_running() is True
            assert asyncio.current_task(loop=leaked) is None

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _drive_reset_fixture()

            assert asyncio.events._get_running_loop() is None
            messages = [str(w.message) for w in caught]
            assert [m for m in messages if "leaked running event loop" in m] == [
                messages[0]
            ], messages
            assert "left by" in messages[0], messages[0]

            with asyncio.Runner() as runner:
                assert runner.run(asyncio.sleep(0, result="ran")) == "ran"
        finally:
            asyncio.events._set_running_loop(None)
            leaked._thread_id = None
            leaked.close()

    def test_reset_reattaches_the_parked_loop_for_a_browser_test(self):
        """Playwright's sync API keeps the running-loop slot pointing at its own
        loop between calls (``_sync`` re-sets it after every call) and its next
        call needs it there. A later test that requests a Playwright fixture
        must find the cached browser loop attached again, or
        ``Browser.new_context`` dies with ``no running event loop``.
        """
        import threading

        parked = asyncio.new_event_loop()
        parked._thread_id = threading.get_ident()
        try:
            e2e_conftest._PARKED_RUNNING_LOOP = parked
            reset = e2e_conftest._reset_event_loop_state_before_each_test.__wrapped__(
                SimpleNamespace(
                    node=SimpleNamespace(nodeid="drive_reset_fixture"),
                    fixturenames=("request", "page", "context"),
                )
            )
            next(reset)
            assert asyncio.events._get_running_loop() is parked, (
                "a browser test must get the parked sync-API loop back"
            )
            reset.close()
        finally:
            asyncio.events._set_running_loop(None)
            e2e_conftest._PARKED_RUNNING_LOOP = None
            parked._thread_id = None
            parked.close()

    def test_reset_keeps_the_cached_browser_loop_across_non_browser_tests(self):
        """A later non-browser test must not replace the cached browser loop.

        The Playwright browser fixtures need their own loop cached across test
        boundaries. A stray pytest-asyncio loop from an unrelated test must be
        detached, but it must not overwrite the cached browser loop that the
        next browser teardown will need.
        """
        import threading

        browser_loop = asyncio.new_event_loop()
        browser_loop._thread_id = threading.get_ident()
        foreign_loop = asyncio.new_event_loop()
        foreign_loop._thread_id = threading.get_ident()
        e2e_conftest._PARKED_RUNNING_LOOP = browser_loop
        asyncio.events._set_running_loop(foreign_loop)
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("ignore")
                _drive_reset_fixture()

            assert e2e_conftest._PARKED_RUNNING_LOOP is browser_loop, (
                "non-browser tests must not overwrite the cached browser loop"
            )
            assert asyncio.events._get_running_loop() is None
        finally:
            asyncio.events._set_running_loop(None)
            e2e_conftest._PARKED_RUNNING_LOOP = None
            foreign_loop._thread_id = None
            foreign_loop.close()
            browser_loop._thread_id = None
            browser_loop.close()

    def test_a_browser_test_populates_the_loop_cache_for_session_teardown(self):
        """The cache needs a producer, or session teardown gets no loop at all.

        Playwright's sync API leaves its own loop in the running-loop slot after
        every call. A browser test must cache exactly that loop; a later
        non-browser test must not replace it; and it must still be attached when
        ``browser.close()`` runs after the final test. Injecting the cache by
        hand cannot catch a missing producer, which is how a version with no
        writer at all passed its own regression test.
        """
        import threading

        tid = threading.get_ident()
        playwright_loop = asyncio.new_event_loop()
        playwright_loop._thread_id = tid
        foreign_loop = asyncio.new_event_loop()
        foreign_loop._thread_id = tid
        e2e_conftest._PARKED_RUNNING_LOOP = None
        try:
            asyncio.events._set_running_loop(playwright_loop)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _drive_reset_fixture_cycle(fixturenames=("request", "page", "context"))
            assert e2e_conftest._PARKED_RUNNING_LOOP is playwright_loop, (
                "a browser test must cache the sync-API loop it leaves behind"
            )

            asyncio.events._set_running_loop(foreign_loop)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _drive_reset_fixture_cycle()
            assert e2e_conftest._PARKED_RUNNING_LOOP is playwright_loop, (
                "a non-browser test must not replace the cached browser loop"
            )
            assert asyncio.events._get_running_loop() is playwright_loop, (
                "browser.close() at session teardown must find the browser loop"
            )
        finally:
            asyncio.events._set_running_loop(None)
            e2e_conftest._PARKED_RUNNING_LOOP = None
            playwright_loop._thread_id = None
            foreign_loop._thread_id = None
            playwright_loop.close()
            foreign_loop.close()

    def test_reset_does_not_reattach_a_closed_parked_loop(self):
        parked = asyncio.new_event_loop()
        parked.close()
        e2e_conftest._PARKED_RUNNING_LOOP = parked
        try:
            _drive_reset_fixture(fixturenames=("page",))
            assert asyncio.events._get_running_loop() is None
        finally:
            e2e_conftest._PARKED_RUNNING_LOOP = None

    def test_reset_leaves_a_genuinely_running_loop_attached(self):
        """Only *stale* running-loop state is cleared, never a live loop."""
        observed: dict = {}

        async def _body():
            live = asyncio.get_running_loop()
            _drive_reset_fixture()
            observed["still_running"] = asyncio.events._get_running_loop() is live

        asyncio.run(_body())

        assert observed["still_running"] is True, (
            "reset must not detach a loop that is genuinely running"
        )


def test_event_loop_reset_detaches_without_deprecated_lookup():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            e2e_conftest._clear_thread_event_loop()
        assert not loop.is_closed()
        with pytest.raises(RuntimeError, match="There is no current event loop"):
            asyncio.get_event_loop_policy().get_event_loop()
    finally:
        loop.close()


class TestSharedClusterOwnership:
    @pytest.fixture(scope="class", autouse=True)
    def e2e_stack(self):
        """Do not start a real cluster while testing the stack fixture itself."""
        yield

    @pytest.fixture(autouse=True)
    def _own_llm_serving_mode(self, monkeypatch):
        """Serve the chat LLMs locally unless a test picks its own mode: an
        unset variable would read the mode from the installed release."""
        _set_llm_serving_env(monkeypatch, LLM_SERVING_LOCAL)

    def test_tracked_video_content_identity_matches_fixture_bytes(self):
        assert e2e_conftest._content_sha256(e2e_conftest.SAMPLE_VIDEO_PATH) == (
            e2e_conftest.SAMPLE_VIDEO_CONTENT_ID
        )

    def test_unrelated_search_hit_does_not_satisfy_sample_precheck(self):
        search_body = {
            "query": e2e_conftest.SAMPLE_VIDEO_CONTENT_ID,
            "profile": PROFILE,
            "strategy": "default",
            "results_count": 1,
            "results": [
                {
                    "document_id": "unrelated_video_seg_0",
                    "source_id": "unrelated_video",
                    "metadata": {
                        "video_id": "unrelated_video",
                        "source_url": (
                            "s3://cogniverse-media/flywheel_org:production/"
                            "unrelated_video.mp4"
                        ),
                    },
                }
            ],
        }

        matches = e2e_conftest._matching_sample_results(
            search_body,
            content_id=e2e_conftest.SAMPLE_VIDEO_CONTENT_ID,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=PROFILE,
            suffix=".mp4",
            media_type="video",
        )

        assert matches == []

    def test_exact_search_hit_proves_tenant_profile_and_persisted_identity(self):
        content_id = e2e_conftest.SAMPLE_VIDEO_CONTENT_ID
        source_url = f"s3://cogniverse-media/{e2e_conftest.TENANT_ID}/{content_id}.mp4"
        expected = {
            "document_id": f"{content_id}_seg_0",
            "source_id": content_id,
            "metadata": {
                "video_id": content_id,
                "source_url": source_url,
            },
        }
        search_body = {
            "query": content_id,
            "profile": PROFILE,
            "strategy": "default",
            "results_count": 2,
            "results": [
                expected,
                {
                    "document_id": "unrelated_video_seg_0",
                    "source_id": "unrelated_video",
                    "metadata": {
                        "video_id": "unrelated_video",
                        "source_url": (
                            "s3://cogniverse-media/flywheel_org:production/"
                            "unrelated_video.mp4"
                        ),
                    },
                },
            ],
        }

        matches = e2e_conftest._matching_sample_results(
            search_body,
            content_id=content_id,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=PROFILE,
            suffix=".mp4",
            media_type="video",
        )

        assert matches == [expected]

    def test_image_profile_hit_matches_on_image_id_identity(self):
        content_id = "1334" + "a" * 60
        source_url = f"s3://cogniverse-ingest/{e2e_conftest.TENANT_ID}/{content_id}.jpg"
        expected = {
            "document_id": f"{content_id}_seg_0",
            "source_id": content_id,
            "metadata": {"image_id": content_id, "source_url": source_url},
        }
        search_body = {
            "query": content_id,
            "profile": IMAGE_PROFILE,
            "strategy": "default",
            "results_count": 1,
            "results": [expected],
        }

        matches = e2e_conftest._matching_sample_results(
            search_body,
            content_id=content_id,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=IMAGE_PROFILE,
            suffix=".jpg",
            media_type="image",
        )

        assert matches == [expected]

    def test_image_hit_without_image_id_is_not_persistence_proof(self):
        # The pre-fix persisted shape: source_url present, identity fields
        # absent. Such a hit must not count as an exact persisted document.
        content_id = "1334" + "a" * 60
        source_url = f"s3://cogniverse-ingest/{e2e_conftest.TENANT_ID}/{content_id}.jpg"
        search_body = {
            "query": content_id,
            "profile": IMAGE_PROFILE,
            "strategy": "default",
            "results_count": 1,
            "results": [
                {
                    "document_id": f"{content_id}_seg_0",
                    "source_id": content_id,
                    "metadata": {"source_url": source_url},
                }
            ],
        }

        matches = e2e_conftest._matching_sample_results(
            search_body,
            content_id=content_id,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=IMAGE_PROFILE,
            suffix=".jpg",
            media_type="image",
        )

        assert matches == []

    def test_search_api_transport_failure_surfaces_error_not_empty(self, monkeypatch):
        def _post(*args, **kwargs):
            raise e2e_conftest.httpx.ConnectError("nope")

        monkeypatch.setattr(e2e_conftest.httpx, "post", _post)
        matches, error = e2e_conftest._search_sample_content(
            content_id=e2e_conftest.SAMPLE_VIDEO_CONTENT_ID,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=PROFILE,
            suffix=".mp4",
            media_type="video",
        )
        assert matches is None
        assert error == "search request failed: ConnectError('nope')"

    def test_search_api_non_200_surfaces_status_and_body(self, monkeypatch):
        class _Resp:
            status_code = 500
            text = '{"detail":"Illegal query"}'

        monkeypatch.setattr(e2e_conftest.httpx, "post", lambda *a, **k: _Resp())
        matches, error = e2e_conftest._search_sample_content(
            content_id=e2e_conftest.SAMPLE_VIDEO_CONTENT_ID,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=PROFILE,
            suffix=".mp4",
            media_type="video",
        )
        assert matches is None
        assert error == 'search returned 500: {"detail":"Illegal query"}'

    def test_search_success_returns_matches_and_no_error(self, monkeypatch):
        content_id = e2e_conftest.SAMPLE_VIDEO_CONTENT_ID
        source_url = f"s3://cogniverse-media/{e2e_conftest.TENANT_ID}/{content_id}.mp4"
        expected = {
            "document_id": f"{content_id}_seg_0",
            "source_id": content_id,
            "metadata": {
                "video_id": content_id,
                "source_url": source_url,
            },
        }
        body = {
            "query": content_id,
            "profile": PROFILE,
            "strategy": "default",
            "results_count": 1,
            "results": [expected],
        }

        class _Resp:
            status_code = 200
            text = ""

            def json(self):
                return body

        sent = []

        def post(url, *, json, timeout):
            sent.append((url, json))
            return _Resp()

        monkeypatch.setattr(e2e_conftest.httpx, "post", post)
        matches, error = e2e_conftest._search_sample_content(
            content_id=content_id,
            tenant_id=e2e_conftest.TENANT_ID,
            profile=PROFILE,
            suffix=".mp4",
            media_type="video",
        )
        assert matches == [expected]
        assert error is None
        assert sent == [
            (
                f"{e2e_conftest.RUNTIME}/search/",
                {
                    "query": content_id,
                    "profile": PROFILE,
                    "top_k": 1000,
                    "tenant_id": e2e_conftest.TENANT_ID,
                    "result_granularity": "segment",
                },
            )
        ]

    def test_a_document_is_matched_under_its_profiles_own_ranking(self):
        profile = "document_text_embeddinggemma2_sv"
        content_id = "a" * 64
        hit = {
            "document_id": f"{content_id}_{content_id}_w0000",
            "source_id": content_id,
            "metadata": {
                "document_id": content_id,
                "document_path": (
                    f"/cache/{e2e_conftest.TENANT_ID.replace(':', '/')}/media/"
                    f"3e/3e13/{content_id}.txt"
                ),
            },
        }

        def matches(strategy):
            return e2e_conftest._matching_sample_results(
                {
                    "query": content_id,
                    "profile": profile,
                    "strategy": strategy,
                    "results_count": 1,
                    "results": [hit],
                },
                content_id=content_id,
                tenant_id=e2e_conftest.TENANT_ID,
                profile=profile,
                suffix=".txt",
                media_type="text/plain",
            )

        assert matches("hybrid_float_bm25") == [hit]
        with pytest.raises(AssertionError):
            matches("default")

    def test_completed_ingestion_result_requires_exact_identity_and_counts(self):
        content_id = e2e_conftest.SAMPLE_VIDEO_CONTENT_ID
        source_url = f"s3://cogniverse-media/{e2e_conftest.TENANT_ID}/{content_id}.mp4"
        result = {
            "video_id": content_id,
            "source_url": source_url,
            "chunks": 3,
            "documents_fed": 3,
        }

        assert (
            e2e_conftest._validate_sample_ingestion_result(
                result,
                content_id=content_id,
                tenant_id=e2e_conftest.TENANT_ID,
                suffix=".mp4",
                expected_documents_fed=3,
            )
            == 3
        )

        for field, invalid in (
            ("video_id", "other-video"),
            ("source_url", "s3://cogniverse-media/other:tenant/file.mp4"),
            ("chunks", 0),
            ("documents_fed", 0),
            ("documents_fed", 2),
        ):
            broken = {**result, field: invalid}
            with pytest.raises(AssertionError):
                e2e_conftest._validate_sample_ingestion_result(
                    broken,
                    content_id=content_id,
                    tenant_id=e2e_conftest.TENANT_ID,
                    suffix=".mp4",
                    expected_documents_fed=3,
                )

    def test_synthetic_fixture_profiles_have_two_exact_modalities(self):
        config = json.loads(
            (e2e_conftest.DATA_ROOT.parent / "configs" / "config.json").read_text()
        )
        expected_profiles = [
            e2e_conftest._active_video_profile_name(config),
            e2e_conftest._configured_image_profile_name(config),
        ]

        profiles = e2e_conftest._synthetic_fixture_profiles(config)

        assert profiles == expected_profiles
        configured = config["backend"]["profiles"]
        assert [configured[name]["type"] for name in profiles] == ["video", "image"]

    def test_sample_frame_is_real_content_from_tracked_video(self):
        frame_path = e2e_conftest._sample_frame_path()

        assert frame_path == (
            e2e_conftest.E2E_ARTIFACT_DIR
            / f"{e2e_conftest.SAMPLE_VIDEO_CONTENT_ID}_frame_0000.jpg"
        )
        assert frame_path.stat().st_size > 10_000
        with Image.open(frame_path) as image:
            assert image.format == "JPEG"
            assert image.size == (640, 480)

    @staticmethod
    def _git(repo_root: Path, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return (result.stdout or "").strip()

    @staticmethod
    def _seed_git_repo(tmp_path: Path) -> tuple[Path, str]:
        repo_root = tmp_path / "repo"
        for relative_path, content in {
            "charts/cogniverse/Chart.yaml": ('version: 0.1.0\nappVersion: "0.1.0"\n'),
            "charts/cogniverse/values.k3s.yaml": "inference: {}\n",
            "charts/cogniverse/values.rocm.yaml": "inference: {}\n",
            "charts/cogniverse/values.modal-llm.yaml": "inference: {}\n",
            "libs/runtime/module.py": "value = 'base'\n",
            "configs/app.yaml": "backend: rocm\n",
            "charts/cogniverse/values.yaml": "replicaCount: 1\n",
            "deploy/app/Dockerfile": "FROM python:3.12-slim\n",
            "clients/web/Dockerfile": "FROM node:22-slim\n",
            "clients/web/.dockerignore": "/node_modules\n",
            "scripts/deploy.sh": "#!/bin/sh\necho base\n",
            "pyproject.toml": (
                '[tool.uv.workspace]\nmembers = ["libs/*"]\n\n'
                "[project]\nname = 'demo'\nversion = '0.1.0'\n"
            ),
            "uv.lock": "lock-version = 1\n",
            ".dockerignore": "__pycache__\n",
            "docs/guide.md": "# docs\n",
            "tests/e2e/guide.py": "VALUE = 'base'\n",
        }.items():
            path = repo_root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

        repo_root.mkdir(parents=True, exist_ok=True)
        TestSharedClusterOwnership._git(repo_root, "init")
        TestSharedClusterOwnership._git(
            repo_root, "config", "user.email", "tests@example.com"
        )
        TestSharedClusterOwnership._git(repo_root, "config", "user.name", "Tests")
        TestSharedClusterOwnership._git(repo_root, "add", "-A")
        TestSharedClusterOwnership._git(repo_root, "commit", "-m", "base")
        return repo_root, TestSharedClusterOwnership._git(
            repo_root, "rev-parse", "HEAD"
        )

    @staticmethod
    def _commit_change(
        repo_root: Path, relative_path: str, content: str, message: str
    ) -> str:
        path = repo_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        TestSharedClusterOwnership._git(repo_root, "add", "-A")
        TestSharedClusterOwnership._git(repo_root, "commit", "-m", message)
        return TestSharedClusterOwnership._git(repo_root, "rev-parse", "HEAD")

    @staticmethod
    def _deploy_input_change(path_name: str) -> tuple[str, str]:
        return {
            "libs": ("libs/runtime/module.py", "value = 'libs-change'\n"),
            "configs": ("configs/app.yaml", "backend: cuda\n"),
            "charts": ("charts/cogniverse/values.yaml", "replicaCount: 2\n"),
            "deploy": ("deploy/app/Dockerfile", "FROM python:3.13-slim\n"),
            "scripts": ("scripts/deploy.sh", "#!/bin/sh\necho changed\n"),
            "pyproject.toml": (
                "pyproject.toml",
                "[project]\nname = 'demo'\nversion = '0.2.0'\n",
            ),
            "uv.lock": ("uv.lock", "lock-version = 2\n"),
            ".dockerignore": (".dockerignore", "__pycache__\n*.tmp\n"),
        }[path_name]

    @staticmethod
    def _current_identity(
        *,
        backend: str = "rocm",
        values_files: list[str] | None = None,
        set_overrides: dict[str, str] | None = None,
        image_tags: tuple[str, ...] | None = None,
    ) -> dict[str, object]:
        return {
            "backend": backend,
            "values_files": tuple(
                values_files
                or [
                    "charts/cogniverse/values.k3s.yaml",
                    "charts/cogniverse/values.rocm.yaml",
                ]
            ),
            "set_overrides": set_overrides
            or {
                "devMode.enabled": "false",
                "runtime.backend": backend,
            },
            "image_tags": image_tags or _expected_e2e_image_tags(backend),
            "chart_digest": _expected_e2e_chart_digest(),
        }

    def test_tests_only_commit_between_deployed_sha_and_head_is_not_stale(
        self, tmp_path
    ):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "tests/e2e/new_check.py",
            "VALUE = 'tests-only'\n",
            "tests-only",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_docs_only_commit_between_deployed_sha_and_head_is_not_stale(
        self, tmp_path
    ):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "docs/guide.md",
            "# docs updated\n",
            "docs-only",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_libs_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "libs/runtime/module.py",
            "value = 'changed'\n",
            "libs-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_configs_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "configs/app.yaml",
            "backend: cuda\n",
            "configs-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_charts_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "charts/cogniverse/values.yaml",
            "replicaCount: 2\n",
            "charts-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_deploy_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "deploy/app/Dockerfile",
            "FROM python:3.13-slim\n",
            "deploy-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_scripts_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "scripts/deploy.sh",
            "#!/bin/sh\necho changed\n",
            "scripts-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_pyproject_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "pyproject.toml",
            "[project]\nname = 'demo'\nversion = '0.2.0'\n",
            "pyproject-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_uv_lock_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            "uv.lock",
            "lock-version = 2\n",
            "uv-lock-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_change_under_dockerignore_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = dict(current_identity)

        self._commit_change(
            repo_root,
            ".dockerignore",
            "__pycache__\n*.tmp\n",
            "dockerignore-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_backend_differs_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity(backend="rocm")
        current_identity = self._current_identity(backend="cuda")
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_values_files_list_differs_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity()
        current_identity = self._current_identity(
            values_files=[
                "charts/cogniverse/values.k3s.yaml",
                "charts/cogniverse/values.cuda.yaml",
            ],
        )
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_set_overrides_differ_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity()
        current_identity = self._current_identity(
            set_overrides={
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "inference.vllm_asr.livenessProbe.failureThreshold": "60",
            }
        )
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_image_tag_tuple_differs_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity()
        current_identity = self._current_identity(
            image_tags=(
                "cogniverse/runtime-rocm:0.1.dev3020-gabcdef123",
                "cogniverse/gliner:0.1.dev2988-gbf5b73d11",
            )
        )
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_hypothetical_new_tag_key_is_preserved(self, monkeypatch, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployment_inputs = {
            "backend": "rocm",
            "image_version": "build-abc",
            "image_versions": dict.fromkeys(images_mod.IMAGE_INPUT_PATHS, "build-abc"),
            "helm_values": [
                repo_root / "charts" / "cogniverse" / "values.k3s.yaml",
                repo_root / "charts" / "cogniverse" / "values.rocm.yaml",
            ],
            "helm_set_overrides": {
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "somefuture.imagesByBackend.rocm.tag": "0.1.dev9999-gdeadbeef00",
            },
        }
        from tests.e2e.deployment import conftest as deployment_conftest

        monkeypatch.setattr(
            deployment_conftest,
            "deployment_helm_inputs",
            lambda project_root, extra_set=None: deployment_inputs,
        )
        monkeypatch.setattr(
            e2e_conftest, "_e2e_deployment_overrides", _expected_e2e_sandbox_overrides
        )
        current_identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)
        deployed_stamp = dict(current_identity)

        assert current_identity == {
            "backend": "rocm",
            "values_files": (
                "charts/cogniverse/values.k3s.yaml",
                "charts/cogniverse/values.rocm.yaml",
            ),
            "set_overrides": {
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "somefuture.imagesByBackend.rocm.tag": "0.1.dev9999-gdeadbeef00",
            },
            "image_tags": (
                "cogniverse/runtime-rocm:build-abc",
                "cogniverse/gliner:build-abc",
            ),
            "chart_digest": _expected_e2e_chart_digest(),
        }
        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("reusable", "")

    def test_tag_only_identity_difference_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity(
            set_overrides={
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "runtime.imagesByBackend.rocm.tag": "0.1.dev3019-g51f8bee27",
            }
        )
        current_identity = self._current_identity(
            set_overrides={
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "runtime.imagesByBackend.rocm.tag": "0.1.dev3020-gabcdef1234",
            }
        )
        deployed_stamp = dict(deployed_identity)

        self._commit_change(
            repo_root,
            "tests/e2e/new_check.py",
            "VALUE = 'tests-only'\n",
            "tests-only",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_tag_only_identity_difference_reaches_tracked_input_diff(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity(
            set_overrides={
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "runtime.imagesByBackend.rocm.tag": "0.1.dev3019-g51f8bee27",
            }
        )
        current_identity = self._current_identity(
            set_overrides={
                "devMode.enabled": "false",
                "runtime.backend": "rocm",
                "runtime.imagesByBackend.rocm.tag": "0.1.dev3020-gabcdef1234",
            }
        )
        deployed_stamp = dict(deployed_identity)

        self._commit_change(
            repo_root,
            "libs/runtime/module.py",
            "value = 'changed'\n",
            "libs-change",
        )

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_unknown_future_tag_key_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity(
            set_overrides={
                "runtime.backend": "rocm",
                "somefuture.imagesByBackend.rocm.tag": "0.1.dev1-gaaaaaaa",
            }
        )
        current_identity = self._current_identity(
            set_overrides={
                "runtime.backend": "rocm",
                "somefuture.imagesByBackend.rocm.tag": "0.1.dev2-gbbbbbbb",
            }
        )
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_key_merely_ending_in_tag_substring_still_invalidates(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        deployed_identity = self._current_identity(
            set_overrides={"runtime.image.tagline": "alpha"}
        )
        current_identity = self._current_identity(
            set_overrides={"runtime.image.tagline": "beta"}
        )
        deployed_stamp = dict(deployed_identity)

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    def test_missing_stamped_identity_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = {}

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deploy stamp is missing or malformed")

    def test_garbage_stamped_identity_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = {**current_identity, "extra": "not-a-stamp"}

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deploy stamp is missing or malformed")

    def test_unknown_stamped_identity_is_stale(self, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        current_identity = self._current_identity()
        deployed_stamp = {
            **current_identity,
            "image_tags": (
                "cogniverse/runtime-cuda:0.1.dev3019-g51f8bee27",
                "cogniverse/gliner:0.1.dev2988-gbf5b73d11",
            ),
        }

        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_stamp, current_identity=current_identity
        ) == ("stale", "deployment identity changed")

    @pytest.mark.parametrize(
        ("llm_serving_env", "llm_serving", "helm_reads_per_identity"),
        _LLM_SERVING_CASES,
    )
    def test_tests_only_commit_keeps_build_tags_and_identity(
        self,
        tmp_path,
        monkeypatch,
        llm_serving_env,
        llm_serving,
        helm_reads_per_identity,
    ):
        repo_root, base_sha = self._seed_git_repo(tmp_path)
        build_calls: list[list[str]] = []
        real_run = subprocess.run

        def dispatch(cmd, **kwargs):
            if cmd and cmd[0] == "git":
                return real_run(cmd, **kwargs)
            build_calls.append(cmd)
            stdout = _modal_release_values_json() if cmd[0] == "helm" else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        _set_llm_serving_env(monkeypatch, llm_serving_env)
        monkeypatch.setattr(images_mod.subprocess, "run", dispatch)
        monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deployment_overrides",
            _expected_e2e_sandbox_overrides,
        )

        baseline_versions = images_mod.dev_versions(repo_root)
        baseline_tags = images_mod.build_images(repo_root, torch_backend="cpu")
        baseline_identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)

        self._commit_change(
            repo_root,
            "tests/e2e/new_check.py",
            "VALUE = 'tests-only'\n",
            "tests-only",
        )

        assert images_mod.dev_versions(repo_root) == baseline_versions
        assert images_mod.build_images(repo_root, torch_backend="cpu") == baseline_tags
        assert baseline_tags == [
            f"cogniverse/runtime-cpu:{baseline_versions['runtime'].replace('+', '-')}",
            f"cogniverse/gliner:{baseline_versions['gliner'].replace('+', '-')}",
        ]
        base_version = f"0.1.dev1-g{base_sha[:9]}"
        assert baseline_identity == self._seeded_repo_identity(
            {
                "runtime": base_version,
                "gliner": base_version,
                "face_embed": base_version,
            },
            llm_serving=llm_serving,
        )
        assert e2e_conftest._effective_e2e_deployment_identity(repo_root) == (
            baseline_identity
        )
        # One build round plus one identity read, before and after the commit;
        # the identity consults the installed release only when the mode is
        # not given.
        assert [call[:4] for call in build_calls] == [
            ["docker", "image", "ls", "--format"],
            ["docker", "build", "-f", "libs/runtime/Dockerfile"],
            ["docker", "build", "-f", "deploy/gliner/Dockerfile"],
            *[_HELM_GET_VALUES[:4]] * helm_reads_per_identity,
        ] * 2
        assert [call for call in build_calls if call[0] == "helm"] == (
            [_HELM_GET_VALUES] * (2 * helm_reads_per_identity)
        )

    @pytest.mark.parametrize(
        (
            "relative_path",
            "content",
            "expected_changed_images",
            "expected_identity_change",
        ),
        [
            (
                "libs/runtime/module.py",
                "value = 'changed'\n",
                {"finetuning", "runtime"},
                True,
            ),
            (
                "configs/config.json",
                '{"backend": "cuda"}\n',
                {"finetuning", "runtime"},
                True,
            ),
            ("charts/cogniverse/values.yaml", "replicaCount: 2\n", set(), True),
            (
                "deploy/pylate/Dockerfile",
                "FROM python:3.13-slim\n",
                {"pylate"},
                False,
            ),
            ("clients/web/src/app.ts", "export {};\n", {"web"}, False),
            (
                "pyproject.toml",
                "[project]\nname = 'demo'\nversion = '0.2.0'\n",
                set(images_mod.IMAGE_INPUT_PATHS),
                True,
            ),
            ("uv.lock", "lock-version = 2\n", {"finetuning", "runtime"}, True),
            (
                ".dockerignore",
                "__pycache__\n*.tmp\n",
                set(images_mod.IMAGE_INPUT_PATHS) - {"web"},
                True,
            ),
        ],
    )
    def test_each_deploy_input_path_has_exact_per_image_expectations(
        self,
        tmp_path,
        monkeypatch,
        relative_path,
        content,
        expected_changed_images,
        expected_identity_change,
    ):
        repo_root, _ = self._seed_git_repo(tmp_path)
        real_run = subprocess.run

        def dispatch(cmd, **kwargs):
            if cmd and cmd[0] == "git":
                return real_run(cmd, **kwargs)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(images_mod.subprocess, "run", dispatch)
        monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deployment_overrides",
            _expected_e2e_sandbox_overrides,
        )

        baseline_versions = images_mod.dev_versions(repo_root)
        baseline_tags = images_mod.build_images(repo_root, torch_backend="cpu")
        baseline_identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)

        self._commit_change(
            repo_root, relative_path, content, f"{relative_path}-change"
        )

        changed_versions = images_mod.dev_versions(repo_root)
        changed_tags = images_mod.build_images(repo_root, torch_backend="cpu")
        changed_identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)

        changed_images = {
            image
            for image in baseline_versions
            if baseline_versions[image] != changed_versions[image]
        }
        assert changed_images == expected_changed_images
        assert baseline_tags == [
            f"cogniverse/runtime-cpu:{baseline_versions['runtime'].replace('+', '-')}",
            f"cogniverse/gliner:{baseline_versions['gliner'].replace('+', '-')}",
        ]
        enabled_images = {"gliner", "runtime"}
        expected_deploy_change = bool(expected_changed_images & enabled_images)
        assert (changed_tags != baseline_tags) is expected_deploy_change
        assert (changed_identity != baseline_identity) is expected_identity_change

    def test_deploy_stamp_round_trips_identity(self, monkeypatch, tmp_path):
        repo_root, _ = self._seed_git_repo(tmp_path)
        monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deployment_overrides",
            _expected_e2e_sandbox_overrides,
        )
        identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)
        rendered: dict[str, str] = {}

        def render(*command, **kwargs):
            stamp_arg = next(
                arg for arg in command if arg.startswith("--from-literal=stamp=")
            )
            rendered["stamp"] = stamp_arg.removeprefix("--from-literal=stamp=")
            return subprocess.CompletedProcess(
                command, 0, stdout="apiVersion: v1\nkind: ConfigMap\n", stderr=""
            )

        monkeypatch.setattr(e2e_conftest, "_kubectl_e2e", render)
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 0, stdout="configured\n", stderr=""
            ),
        )

        e2e_conftest._stamp_e2e_deploy_state(identity)

        assert rendered["stamp"] == json.dumps(
            identity, sort_keys=True, separators=(",", ":")
        )

        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args, 0, stdout=rendered["stamp"], stderr=""
            ),
        )

        assert e2e_conftest._read_e2e_deploy_state() == identity

    def test_deploy_state_machine_uses_exact_identity(self, tmp_path, monkeypatch):
        repo_root, _ = self._seed_git_repo(tmp_path)
        monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deployment_overrides",
            _expected_e2e_sandbox_overrides,
        )
        deployed_identity = e2e_conftest._effective_e2e_deployment_identity(repo_root)
        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_identity, current_identity=deployed_identity
        ) == ("reusable", "")

        changed_identity = {
            **deployed_identity,
            "set_overrides": {
                **deployed_identity["set_overrides"],
                "runtime.imagesByBackend.rocm.tag": "0.1.dev9999-gdeadbeef0",
            },
        }
        assert e2e_conftest._e2e_deploy_reuse_state(
            repo_root, deployed_identity, current_identity=changed_identity
        ) == ("stale", "deployment identity changed")

    def test_dirty_worktree_at_deploy_time_raises_and_skips_deploy(
        self, monkeypatch, tmp_path
    ):
        repo_root, _ = self._seed_git_repo(tmp_path)
        (repo_root / "libs" / "runtime" / "module.py").write_text("value = 'dirty'\n")

        import cogniverse_cli.cluster as cluster_cli

        from tests.e2e.deployment import conftest as deployment_conftest

        calls = {"create": [], "deploy": []}
        monkeypatch.setattr(e2e_conftest, "_e2e_repo_root", lambda: repo_root)
        monkeypatch.setattr(cluster_cli, "list_cluster_states", lambda: [])
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: ("absent", ""),
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_effective_e2e_deployment_identity",
            lambda repo_root: {
                "backend": "rocm",
                "values_files": (
                    "charts/cogniverse/values.k3s.yaml",
                    "charts/cogniverse/values.rocm.yaml",
                ),
                "set_overrides": _expected_e2e_deployment_set_overrides(),
                "image_tags": _expected_e2e_image_tags(),
                "chart_digest": _expected_e2e_chart_digest(),
            },
        )
        monkeypatch.setattr(
            deployment_conftest,
            "create_test_cluster",
            lambda *args, **kwargs: calls["create"].append((args, kwargs)),
        )
        monkeypatch.setattr(
            deployment_conftest,
            "deploy_stack",
            lambda *args, **kwargs: calls["deploy"].append((args, kwargs)),
        )
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: True)
        monkeypatch.setattr(
            e2e_conftest, "_required_e2e_models_ready", lambda: (True, "")
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_stop_dev_cluster_and_free_ports",
            lambda: None,
        )
        monkeypatch.setattr(e2e_conftest, "_ensure_stack_running", lambda: True)
        monkeypatch.setattr(e2e_conftest, "_stamp_e2e_deploy_state", lambda value: None)
        monkeypatch.setattr(e2e_conftest, "_restore_stale_cronworkflows", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_suspend_cronworkflows_for_session", list)
        monkeypatch.setattr(e2e_conftest, "_bootstrap_tenant_and_schemas", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_video", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_frame", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_audio", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ensure_host_sandbox_gateway", lambda: None)
        monkeypatch.setattr(
            e2e_conftest,
            "_sync_sandbox_into_cluster",
            lambda kube_context, *, roll_runtime: None,
        )
        monkeypatch.setattr(
            e2e_conftest, "_restore_cronworkflows", lambda cron_restore: None
        )

        boundaries = _stub_stack_boundaries(monkeypatch)
        request = _stack_request()
        with pytest.raises(RuntimeError, match="commit first"):
            stack = e2e_conftest.e2e_stack.__wrapped__(request, {})
            next(stack)

        from tests.e2e import run_lock

        assert boundaries == {
            "acquire": [run_lock.default_lock_path()],
            "release": [],
            "residency": [True],
            "hold_triggers": [],
            "release_triggers": [],
            "modal_warm": [True],
            "ingest_documents": [],
            "ingest_evaluation_corpus": [],
        }
        assert len(request.finalizers) == 1

        assert calls == {"create": [], "deploy": []}

    def test_required_model_probe_checks_the_exact_embedder_and_backend_asr(
        self, monkeypatch
    ):
        import tests.utils.vllm_sidecar as sidecar_module

        probes: list[tuple[str, str, float]] = []
        monkeypatch.setattr(
            sidecar_module,
            "serves_exact_model",
            lambda url, model, timeout: probes.append((url, model, timeout)) or True,
        )

        assert e2e_conftest._required_e2e_models_ready("rocm") == (True, "")
        assert probes == [
            (
                "http://127.0.0.1:33903",
                "google/embeddinggemma-2",
                5.0,
            ),
            (
                "http://127.0.0.1:33905",
                "openai/whisper-large-v3-turbo",
                5.0,
            ),
        ]

    def test_required_model_probe_rejects_wrong_asr_identity(self, monkeypatch):
        import tests.utils.vllm_sidecar as sidecar_module

        monkeypatch.setattr(
            sidecar_module,
            "serves_exact_model",
            lambda url, model, timeout: model == "google/embeddinggemma-2",
        )

        assert e2e_conftest._required_e2e_models_ready("cpu") == (
            False,
            "openai/whisper-tiny is not served exactly at "
            "http://127.0.0.1:33905/v1/models",
        )

    def test_semantic_router_probe_rejects_a_dead_port(self, monkeypatch):
        def _dead_port(*args, **kwargs):
            request = e2e_conftest.httpx.Request("GET", args[0])
            raise e2e_conftest.httpx.ConnectError("boom", request=request)

        monkeypatch.setattr(e2e_conftest.httpx, "get", _dead_port)

        assert e2e_conftest._required_e2e_semantic_router_ready() == (
            False,
            "semantic-router envoy readiness failed at "
            "http://localhost:33881/v1/models; error=boom",
        )

    def test_running_cluster_is_not_reused_with_a_wrong_required_model(
        self, monkeypatch
    ):
        import cogniverse_cli.cluster as cluster_cli

        monkeypatch.setattr(
            cluster_cli,
            "list_cluster_states",
            lambda: [
                {
                    "name": "cogniverse-e2e",
                    "servers_running": 1,
                    "servers_count": 1,
                }
            ],
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 0),
        )
        monkeypatch.setattr(
            e2e_conftest, "_read_e2e_deploy_state", lambda: self._current_identity()
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deploy_reuse_state",
            lambda repo_root, deployed_state, current_identity=None: (
                "reusable",
                "",
            ),
        )
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: True)
        monkeypatch.setattr(
            e2e_conftest,
            "_required_e2e_models_ready",
            lambda: (
                False,
                "openai/whisper-large-v3-turbo is not served exactly at "
                "http://127.0.0.1:33905/v1/models",
            ),
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_required_e2e_semantic_router_ready",
            lambda: (True, ""),
        )

        assert e2e_conftest._e2e_cluster_state() == (
            "unhealthy",
            "openai/whisper-large-v3-turbo is not served exactly at "
            "http://127.0.0.1:33905/v1/models",
        )

    def _reusable_cluster_up_to_ports(self, monkeypatch, port_bindings):
        import cogniverse_cli.cluster as cluster_cli

        monkeypatch.setattr(
            cluster_cli,
            "list_cluster_states",
            lambda: [
                {
                    "name": "cogniverse-e2e",
                    "servers_running": 1,
                    "servers_count": 1,
                }
            ],
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 0),
        )
        monkeypatch.setattr(
            e2e_conftest, "_read_e2e_deploy_state", lambda: self._current_identity()
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deploy_reuse_state",
            lambda repo_root, deployed_state, current_identity=None: (
                "reusable",
                "",
            ),
        )
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: True)
        monkeypatch.setattr(
            e2e_conftest, "_required_e2e_models_ready", lambda: (True, "")
        )
        monkeypatch.setattr(
            e2e_conftest, "_required_e2e_semantic_router_ready", lambda: (True, "")
        )
        commands: list[list[str]] = []

        def docker(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(
                command, 0, stdout=json.dumps(port_bindings), stderr=""
            )

        monkeypatch.setattr(e2e_conftest.subprocess, "run", docker)
        return commands

    @staticmethod
    def _bindings(mappings):
        return {
            f"{node}/tcp": [{"HostIp": "", "HostPort": str(host)}]
            for host, node in mappings.items()
        }

    def test_cluster_missing_a_published_sidecar_port_is_not_reused(self, monkeypatch):
        """A cluster whose loadbalancer lacks one sidecar's 33911:29011 mapping
        serves every other port, so only the port check can tell."""
        published = {
            host: node
            for host, node in e2e_conftest.E2E_HOST_PORTS.items()
            if host != 33911
        }
        commands = self._reusable_cluster_up_to_ports(
            monkeypatch, self._bindings(published)
        )

        assert e2e_conftest._e2e_cluster_state() == (
            "unhealthy",
            "the loadbalancer does not publish 33911:29011; publish them with "
            "`k3d cluster edit cogniverse-e2e --port-add "
            "33911:29011@loadbalancer`, which recreates only the loadbalancer",
        )
        assert commands == [
            [
                "docker",
                "inspect",
                "k3d-cogniverse-e2e-serverlb",
                "--format",
                "{{json .HostConfig.PortBindings}}",
            ]
        ]

    def test_cluster_publishing_every_mapping_is_reused(self, monkeypatch):
        self._reusable_cluster_up_to_ports(
            monkeypatch, self._bindings(e2e_conftest.E2E_HOST_PORTS)
        )

        assert e2e_conftest._e2e_cluster_state() == ("reusable", "")

    def _unstamped_cluster(self, monkeypatch, *, shipped_settings_tests=()):
        """A healthy cluster whose stamp is not this checkout's; records each
        read of its release."""
        self._reusable_cluster_up_to_ports(
            monkeypatch, self._bindings(e2e_conftest.E2E_HOST_PORTS)
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deploy_reuse_state",
            lambda repo_root, deployed_state, current_identity=None: (
                "stale",
                "deployment identity changed",
            ),
        )
        monkeypatch.setattr(
            e2e_conftest, "_e2e_shipped_settings_tests", shipped_settings_tests
        )
        release_reads: list[str] = []
        return release_reads

    def test_unstamped_cluster_whose_release_needs_no_deploy_is_reused(
        self, monkeypatch
    ):
        release_reads = self._unstamped_cluster(monkeypatch)
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_release_reuse_problems",
            lambda: release_reads.append("read") or [],
        )

        assert e2e_conftest._e2e_cluster_state() == ("reusable", "")
        assert release_reads == ["read"]

    def test_unstamped_cluster_still_passes_the_health_gates(self, monkeypatch):
        self._unstamped_cluster(monkeypatch)
        monkeypatch.setattr(e2e_conftest, "_e2e_release_reuse_problems", list)
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: False)

        assert e2e_conftest._e2e_cluster_state() == (
            "unhealthy",
            f"runtime readiness failed at {e2e_conftest.RUNTIME}",
        )

    def test_unstamped_cluster_is_stale_by_each_release_difference(self, monkeypatch):
        self._unstamped_cluster(monkeypatch)
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_release_reuse_problems",
            lambda: [
                "values.k3s.yaml changed since the release was installed",
                "Deployment cogniverse-runtime differs at "
                "spec.template.spec.containers[0].image",
            ],
        )

        assert e2e_conftest._e2e_cluster_state() == (
            "stale",
            "deployment identity changed; "
            "values.k3s.yaml changed since the release was installed; "
            "Deployment cogniverse-runtime differs at "
            "spec.template.spec.containers[0].image",
        )

    def test_unstamped_cluster_with_an_unreadable_release_is_unhealthy(
        self, monkeypatch
    ):
        from tests.e2e.release import ReleaseUnreadableError

        self._unstamped_cluster(monkeypatch)

        def unreadable():
            raise ReleaseUnreadableError("helm get manifest ... exited 1: timeout")

        monkeypatch.setattr(e2e_conftest, "_e2e_release_reuse_problems", unreadable)

        assert e2e_conftest._e2e_cluster_state() == (
            "unhealthy",
            "the Helm release could not be read: "
            "helm get manifest ... exited 1: timeout",
        )

    def test_unstamped_cluster_is_stale_for_tests_needing_shipped_settings(
        self, monkeypatch
    ):
        release_reads = self._unstamped_cluster(
            monkeypatch,
            shipped_settings_tests=(
                "tests/e2e/test_quality_monitor_e2e.py::TestA::test_one",
                "tests/e2e/test_quality_monitor_e2e.py::TestA::test_two",
            ),
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_release_reuse_problems",
            lambda: release_reads.append("read") or [],
        )

        assert e2e_conftest._e2e_cluster_state() == (
            "stale",
            "deployment identity changed; 2 selected tests need the shipped "
            "settings, first tests/e2e/test_quality_monitor_e2e.py::TestA::test_one",
        )
        assert release_reads == []

    def test_stamped_cluster_is_reused_without_reading_the_release(self, monkeypatch):
        self._reusable_cluster_up_to_ports(
            monkeypatch, self._bindings(e2e_conftest.E2E_HOST_PORTS)
        )
        release_reads: list[str] = []
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_release_reuse_problems",
            lambda: release_reads.append("read") or ["unexpected"],
        )

        assert e2e_conftest._e2e_cluster_state() == ("reusable", "")
        assert release_reads == []

    def test_a_sidecar_port_published_on_another_host_port_is_missing(
        self, monkeypatch
    ):
        published = dict(e2e_conftest.E2E_HOST_PORTS)
        del published[33911]
        published[29011] = 29011
        self._reusable_cluster_up_to_ports(monkeypatch, self._bindings(published))

        state, detail = e2e_conftest._e2e_cluster_state()

        assert state == "unhealthy"
        assert "does not publish 33911:29011;" in detail, detail

    def test_loadbalancer_inspection_failure_is_unhealthy(self, monkeypatch):
        self._reusable_cluster_up_to_ports(monkeypatch, {})
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda command, **kwargs: subprocess.CompletedProcess(
                command, 1, stdout="", stderr="No such object"
            ),
        )

        assert e2e_conftest._e2e_cluster_state() == (
            "unhealthy",
            "loadbalancer port inspection failed: docker inspect "
            "k3d-cogniverse-e2e-serverlb --format "
            "'{{json .HostConfig.PortBindings}}'\nstderr: No such object",
        )

    def test_started_cluster_waits_for_cluster_runtime_models_and_state(
        self, monkeypatch
    ):
        states = iter(
            [
                ("stopped", ""),
                ("unhealthy", "the cogniverse namespace is unreachable"),
                ("unhealthy", "required model is still loading"),
                ("reusable", ""),
            ]
        )
        sleeps: list[float] = []
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: next(states),
        )
        monkeypatch.setattr(e2e_conftest._time, "sleep", sleeps.append)

        assert e2e_conftest._wait_for_e2e_reuse_convergence(
            timeout_s=60, poll_interval_s=2
        ) == ("reusable", "")
        assert sleeps == [2, 2, 2]

    def test_started_cluster_convergence_has_a_hard_deadline(self, monkeypatch):
        times = iter([10.0, 11.0, 13.0])
        sleeps: list[float] = []
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: ("unhealthy", "required model is still loading"),
        )
        monkeypatch.setattr(e2e_conftest._time, "monotonic", lambda: next(times))
        monkeypatch.setattr(e2e_conftest._time, "sleep", sleeps.append)

        assert e2e_conftest._wait_for_e2e_reuse_convergence(
            timeout_s=2, poll_interval_s=0.5
        ) == (
            "unhealthy",
            "cluster did not converge within 2s; last state was unhealthy: "
            "required model is still loading",
        )
        assert sleeps == [0.5]

    def test_started_cluster_does_not_treat_transient_absence_as_converged(
        self, monkeypatch
    ):
        states = iter(
            [
                ("absent", ""),
                ("stopped", ""),
                ("reusable", ""),
            ]
        )
        sleeps: list[float] = []
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: next(states),
        )
        monkeypatch.setattr(e2e_conftest._time, "sleep", sleeps.append)

        assert e2e_conftest._wait_for_e2e_reuse_convergence(
            timeout_s=60, poll_interval_s=2
        ) == ("reusable", "")
        assert sleeps == [2, 2]

    def test_deploy_stamp_render_failure_reports_command_and_stderr(self, monkeypatch):
        stamp = self._current_identity()
        stamp_json = json.dumps(stamp, sort_keys=True, separators=(",", ":"))
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args, 17, stdout="", stderr="render denied"
            ),
        )
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("apply was attempted after render failure")
            ),
        )

        with pytest.raises(RuntimeError) as raised:
            e2e_conftest._stamp_e2e_deploy_state(stamp)

        assert str(raised.value) == (
            "kubectl command failed with exit 17: kubectl --context "
            "k3d-cogniverse-e2e -n cogniverse create configmap "
            f"e2e-deploy-state '--from-literal=stamp={stamp_json}' "
            "--dry-run=client -o yaml\nstderr: render denied"
        )

    def test_deploy_stamp_apply_failure_reports_command_and_stderr(self, monkeypatch):
        stamp = self._current_identity()
        manifest = "apiVersion: v1\nkind: ConfigMap\n"
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args, 0, stdout=manifest, stderr=""
            ),
        )

        def fail_apply(command, **kwargs):
            assert kwargs["input"] == manifest
            return subprocess.CompletedProcess(
                command, 23, stdout="", stderr="apply denied"
            )

        monkeypatch.setattr(e2e_conftest.subprocess, "run", fail_apply)

        with pytest.raises(RuntimeError) as raised:
            e2e_conftest._stamp_e2e_deploy_state(stamp)

        assert str(raised.value) == (
            "kubectl command failed with exit 23: kubectl --context "
            "k3d-cogniverse-e2e apply -f -\nstderr: apply denied"
        )

    def test_deploy_stamp_applies_rendered_manifest_once(self, monkeypatch):
        stamp = self._current_identity()
        manifest = "apiVersion: v1\nkind: ConfigMap\n"
        applied: list[tuple[list[str], dict]] = []
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args, 0, stdout=manifest, stderr=""
            ),
        )

        def apply(command, **kwargs):
            applied.append((command, kwargs))
            return subprocess.CompletedProcess(
                command, 0, stdout="configured\n", stderr=""
            )

        monkeypatch.setattr(e2e_conftest.subprocess, "run", apply)

        e2e_conftest._stamp_e2e_deploy_state(stamp)

        assert len(applied) == 1
        assert applied[0][0] == [
            "kubectl",
            "--context",
            e2e_conftest.KUBECTL_CONTEXT,
            "apply",
            "-f",
            "-",
        ]
        assert applied[0][1]["input"] == manifest

    def _start_stack(
        self,
        monkeypatch,
        *,
        cluster_states,
        force_fresh,
        repo_root: Path | None = None,
        mid_build=None,
        calls: dict[str, list] | None = None,
        llm_serving_env: str | None = LLM_SERVING_LOCAL,
        modal_warmed: bool = False,
    ):
        """Drive ``e2e_stack`` with every cluster boundary stubbed.

        With ``repo_root`` the deployment identity is the REAL one read from
        that git repo (git runs for real, everything else is stubbed) and
        ``mid_build`` runs inside the stubbed ``deploy_stack`` — the window in
        which the working tree can change under a build. ``llm_serving_env``
        is what ``COGNIVERSE_LLM_SERVING`` holds (``None`` unsets it); the
        installed release ``helm get values`` reports serves from Modal.
        """
        import cogniverse_cli.cluster as cluster_cli

        from tests.e2e.deployment import conftest as deployment_conftest

        calls = calls if calls is not None else {}
        for key in (
            "identity",
            "start",
            "stop_dev",
            "create",
            "deploy",
            "healthy",
            "models",
            "stamp",
            "delete",
            "sandbox",
            "helm",
        ):
            calls.setdefault(key, [])
        if force_fresh:
            monkeypatch.setenv("E2E_FRESH", "1")
        else:
            monkeypatch.delenv("E2E_FRESH", raising=False)
        _set_llm_serving_env(monkeypatch, llm_serving_env)
        if cluster_states:
            cluster_state_values = iter(
                [
                    (
                        "stopped" if state["servers_running"] == 0 else "reusable",
                        "",
                    )
                    for state in cluster_states
                ]
            )
        else:
            cluster_state_values = iter([("absent", "")])
        sandbox_overrides = _expected_e2e_sandbox_overrides()
        deployment_identity = {
            "backend": "rocm",
            "values_files": (
                "charts/cogniverse/values.k3s.yaml",
                "charts/cogniverse/values.rocm.yaml",
            ),
            "set_overrides": _expected_e2e_deployment_set_overrides(),
            "image_tags": _expected_e2e_image_tags(),
            "chart_digest": _expected_e2e_chart_digest(),
        }
        monkeypatch.setattr(cluster_cli, "list_cluster_states", lambda: cluster_states)
        monkeypatch.setattr(
            cluster_cli, "start_cluster", lambda name: calls["start"].append(name)
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: next(cluster_state_values),
        )
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: True)
        monkeypatch.setattr(
            e2e_conftest,
            "_required_e2e_models_ready",
            lambda: calls["models"].append(None) or (True, ""),
        )
        if repo_root is None:
            monkeypatch.setattr(
                e2e_conftest,
                "_effective_e2e_deployment_identity",
                lambda repo_root: (
                    calls["identity"].append(deployment_identity) or deployment_identity
                ),
            )
        else:
            real_identity = e2e_conftest._effective_e2e_deployment_identity

            def record_identity(root):
                identity = real_identity(root)
                calls["identity"].append(identity)
                return identity

            monkeypatch.setattr(e2e_conftest, "_e2e_repo_root", lambda: repo_root)
            monkeypatch.setattr(
                e2e_conftest, "_effective_e2e_deployment_identity", record_identity
            )
            monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_deployment_overrides",
            lambda: sandbox_overrides,
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_stop_dev_cluster_and_free_ports",
            lambda: calls["stop_dev"].append(None),
        )
        monkeypatch.setattr(
            deployment_conftest,
            "create_test_cluster",
            lambda name, **kwargs: calls["create"].append((name, kwargs)),
        )

        def deploy(*args, **kwargs):
            calls["deploy"].append((args, kwargs))
            calls["sandbox"].append("deploy")
            if mid_build is not None:
                mid_build()

        monkeypatch.setattr(deployment_conftest, "deploy_stack", deploy)
        monkeypatch.setattr(
            e2e_conftest,
            "_ensure_stack_running",
            lambda: calls["healthy"].append(None) or True,
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_stamp_e2e_deploy_state",
            lambda value: calls["stamp"].append(value),
        )
        monkeypatch.setattr(
            deployment_conftest,
            "delete_test_cluster",
            lambda name: calls["delete"].append(name),
        )
        real_run = subprocess.run

        def run(cmd, *args, **kwargs):
            if repo_root is not None and cmd and cmd[0] == "git":
                return real_run(cmd, *args, **kwargs)
            if cmd and cmd[0] == "helm":
                calls["helm"].append(list(cmd))
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=_modal_release_values_json(), stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(e2e_conftest.subprocess, "run", run)
        monkeypatch.setattr(e2e_conftest, "_restore_stale_cronworkflows", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_suspend_cronworkflows_for_session", list)
        monkeypatch.setattr(e2e_conftest, "_bootstrap_tenant_and_schemas", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_video", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_frame", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_audio", lambda: None)
        monkeypatch.setattr(
            e2e_conftest,
            "_ensure_host_sandbox_gateway",
            lambda: calls["sandbox"].append("host-gateway"),
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_sync_sandbox_into_cluster",
            lambda kube_context, *, roll_runtime: calls["sandbox"].append(
                ("sync", kube_context, roll_runtime)
            ),
        )
        monkeypatch.setattr(
            e2e_conftest, "_restore_cronworkflows", lambda cron_restore: None
        )

        calls["boundaries"] = _stub_stack_boundaries(
            monkeypatch, modal_warmed=modal_warmed
        )
        calls["request"] = _stack_request()
        stack = e2e_conftest.e2e_stack.__wrapped__(calls["request"], {})
        next(stack)
        return stack, calls

    def test_a_warmed_modal_chat_model_is_released_with_the_session(self, monkeypatch):
        stack, calls = self._start_stack(
            monkeypatch, cluster_states=[], force_fresh=False, modal_warmed=True
        )

        assert calls["boundaries"]["modal_warm"] == [True]
        assert calls["request"].finalizers[-1] is (
            e2e_conftest._release_modal_chat_models
        )
        stack.close()

    def test_absent_shared_cluster_is_created_with_exact_deployment(self, monkeypatch):
        stack, calls = self._start_stack(
            monkeypatch, cluster_states=[], force_fresh=False
        )
        from tests.e2e import run_lock

        holder = session_trigger_holder(e2e_conftest._cron_session_token())
        assert calls["boundaries"] == {
            "acquire": [run_lock.default_lock_path()],
            "release": [],
            "residency": [True],
            "hold_triggers": [(holder, SESSION_TRIGGER_HOLD_SECONDS)],
            "release_triggers": [],
            "modal_warm": [True],
            "ingest_documents": [True],
            "ingest_evaluation_corpus": [True],
        }
        assert len(calls["request"].finalizers) == 1

        assert calls["create"] == [
            (
                "cogniverse-e2e",
                {
                    "ports": [
                        f"{host}:{node}"
                        for host, node in e2e_conftest.E2E_HOST_PORTS.items()
                    ],
                    "share_host_storage": False,
                },
            )
        ]
        assert calls["deploy"] == [
            (
                ("cogniverse-e2e", "cogniverse"),
                {
                    "extra_set": _expected_e2e_sandbox_overrides(),
                },
            )
        ]
        assert calls["healthy"] == [None]
        assert calls["models"] == [None]
        expected_identity = {
            "backend": "rocm",
            "values_files": (
                "charts/cogniverse/values.k3s.yaml",
                "charts/cogniverse/values.rocm.yaml",
            ),
            "set_overrides": _expected_e2e_deployment_set_overrides(),
            "image_tags": _expected_e2e_image_tags(),
            "chart_digest": _expected_e2e_chart_digest(),
        }
        # Read once before the build and once after: the two reads are what
        # the mid-build drift guard compares.
        assert calls["identity"] == [expected_identity, expected_identity]
        # Host gateway first (its port feeds the deploy identity), then the
        # cluster sync, then Helm — the runtime's subPath mounts need the
        # secret/configmaps at pod start.
        assert calls["sandbox"] == [
            "host-gateway",
            ("sync", "k3d-cogniverse-e2e", False),
            "deploy",
        ]
        assert calls["stamp"] == [
            {
                "backend": "rocm",
                "values_files": (
                    "charts/cogniverse/values.k3s.yaml",
                    "charts/cogniverse/values.rocm.yaml",
                ),
                "set_overrides": _expected_e2e_deployment_set_overrides(),
                "image_tags": _expected_e2e_image_tags(),
                "chart_digest": _expected_e2e_chart_digest(),
            }
        ]
        stack.close()

    @staticmethod
    def _seeded_repo_identity(
        versions: dict[str, str], *, llm_serving: str = LLM_SERVING_LOCAL
    ) -> dict[str, object]:
        """Exact deployment identity of ``_seed_git_repo`` when each image
        family's newest input commit resolves to ``versions[family]`` and the
        chat LLMs are served in ``llm_serving`` mode."""
        return {
            "backend": "rocm",
            "values_files": _seeded_values_files(llm_serving),
            "set_overrides": {
                **_expected_e2e_deployment_set_overrides(),
                "runtime.imagesByBackend.rocm.tag": versions["runtime"],
                "inference.gliner.image.tag": versions["gliner"],
                # Enabled by the e2e overrides alone, so pinned from them.
                "inference.face_embed.image.tag": versions["face_embed"],
            },
            "image_tags": (
                f"cogniverse/runtime-rocm:{versions['runtime']}",
                f"cogniverse/gliner:{versions['gliner']}",
            ),
            "chart_digest": _expected_e2e_chart_digest(),
        }

    @pytest.mark.parametrize(
        ("llm_serving_env", "llm_serving", "helm_reads_per_identity"),
        _LLM_SERVING_CASES,
    )
    def test_tests_only_commit_during_image_build_does_not_fail_the_run(
        self,
        monkeypatch,
        tmp_path,
        llm_serving_env,
        llm_serving,
        helm_reads_per_identity,
    ):
        """HEAD moving on a commit that touches no deployment input is not
        a changed deployment: the identity read after the build equals the
        one read before it, the guard stays quiet, and that identity is
        stamped."""
        repo_root, base_sha = self._seed_git_repo(tmp_path)
        committed: list[str] = []

        stack, calls = self._start_stack(
            monkeypatch,
            cluster_states=[],
            force_fresh=False,
            repo_root=repo_root,
            mid_build=lambda: committed.append(
                self._commit_change(
                    repo_root,
                    "tests/e2e/new_check.py",
                    "VALUE = 'tests-only'\n",
                    "tests-only",
                )
            ),
            llm_serving_env=llm_serving_env,
        )
        stack.close()

        base_version = f"0.1.dev1-g{base_sha[:9]}"
        identity = self._seeded_repo_identity(
            {
                "runtime": base_version,
                "gliner": base_version,
                "face_embed": base_version,
            },
            llm_serving=llm_serving,
        )
        assert self._git(repo_root, "rev-parse", "HEAD") == committed[0]
        assert committed[0] != base_sha
        assert calls["identity"] == [identity, identity]
        assert calls["helm"] == [_HELM_GET_VALUES] * (2 * helm_reads_per_identity)
        assert calls["stamp"] == [identity]

    @pytest.mark.parametrize(
        ("llm_serving_env", "llm_serving", "helm_reads_per_identity"),
        _LLM_SERVING_CASES,
    )
    def test_deploy_input_commit_during_image_build_fails_naming_the_fields(
        self,
        monkeypatch,
        tmp_path,
        llm_serving_env,
        llm_serving,
        helm_reads_per_identity,
    ):
        """A ``libs/runtime`` commit landing mid-build moves the runtime image
        tag and the Helm override that points at it. The run fails before
        stamping, and the message names exactly those two fields with the
        old and new values."""
        repo_root, base_sha = self._seed_git_repo(tmp_path)
        committed: list[str] = []
        calls: dict[str, list] = {}

        with pytest.raises(pytest.fail.Exception) as raised:
            self._start_stack(
                monkeypatch,
                cluster_states=[],
                force_fresh=False,
                repo_root=repo_root,
                mid_build=lambda: committed.append(
                    self._commit_change(
                        repo_root,
                        "libs/runtime/module.py",
                        "value = 'libs-change'\n",
                        "libs-change",
                    )
                ),
                calls=calls,
                llm_serving_env=llm_serving_env,
            )

        base_version = f"0.1.dev1-g{base_sha[:9]}"
        runtime_version = f"0.1.dev2-g{committed[0][:9]}"
        assert str(raised.value) == (
            "deployment identity changed while the e2e stack was being built: "
            f"image_tags: removed ('cogniverse/runtime-rocm:{base_version}',), "
            f"added ('cogniverse/runtime-rocm:{runtime_version}',); "
            "set_overrides: runtime.imagesByBackend.rocm.tag="
            f"'{base_version}' -> '{runtime_version}'; "
            "rerun against a stable tree"
        )
        assert calls["identity"] == [
            self._seeded_repo_identity(
                {
                    "runtime": base_version,
                    "gliner": base_version,
                    "face_embed": base_version,
                },
                llm_serving=llm_serving,
            ),
            self._seeded_repo_identity(
                {
                    "runtime": runtime_version,
                    "gliner": base_version,
                    "face_embed": base_version,
                },
                llm_serving=llm_serving,
            ),
        ]
        assert calls["helm"] == [_HELM_GET_VALUES] * (2 * helm_reads_per_identity)
        assert calls["stamp"] == []

    @pytest.mark.parametrize(
        ("llm_serving_env", "llm_serving", "helm_reads_per_identity"),
        _LLM_SERVING_CASES,
    )
    def test_chart_commit_during_image_build_fails_naming_the_chart_digest(
        self,
        monkeypatch,
        tmp_path,
        llm_serving_env,
        llm_serving,
        helm_reads_per_identity,
    ):
        """``charts/`` is outside every image's input set, so a chart commit
        moves only the chart digest — and that alone fails the run."""
        repo_root, base_sha = self._seed_git_repo(tmp_path)
        calls: dict[str, list] = {}

        with pytest.raises(pytest.fail.Exception) as raised:
            self._start_stack(
                monkeypatch,
                cluster_states=[],
                force_fresh=False,
                repo_root=repo_root,
                mid_build=lambda: self._commit_change(
                    repo_root,
                    "charts/cogniverse/values.yaml",
                    "replicaCount: 2\n",
                    "chart-change",
                ),
                calls=calls,
                llm_serving_env=llm_serving_env,
            )

        changed_digest = (
            "sha256:11c57e91bd40eb3cc02142e4ae9b02141380a713dff417e2246d551758aceeea"
        )
        assert str(raised.value) == (
            "deployment identity changed while the e2e stack was being built: "
            f"chart_digest: '{_expected_e2e_chart_digest()}' -> "
            f"'{changed_digest}'; rerun against a stable tree"
        )
        base_version = f"0.1.dev1-g{base_sha[:9]}"
        identity = self._seeded_repo_identity(
            {
                "runtime": base_version,
                "gliner": base_version,
                "face_embed": base_version,
            },
            llm_serving=llm_serving,
        )
        assert calls["identity"] == [
            identity,
            {**identity, "chart_digest": changed_digest},
        ]
        assert calls["helm"] == [_HELM_GET_VALUES] * (2 * helm_reads_per_identity)
        assert calls["stamp"] == []

    @pytest.mark.parametrize(
        ("llm_serving_env", "llm_serving", "helm_reads_per_identity"),
        _LLM_SERVING_CASES,
    )
    def test_uncommitted_deploy_input_edit_during_image_build_fails_the_run(
        self,
        monkeypatch,
        tmp_path,
        llm_serving_env,
        llm_serving,
        helm_reads_per_identity,
    ):
        """An uncommitted edit is invisible to the git-derived identity, so
        cleanliness is checked again after the build as its own axis: the
        tree was clean going in, went dirty under the build, and the run
        fails naming the dirty path without stamping."""
        repo_root, base_sha = self._seed_git_repo(tmp_path)
        calls: dict[str, list] = {}

        with pytest.raises(pytest.fail.Exception) as raised:
            self._start_stack(
                monkeypatch,
                cluster_states=[],
                force_fresh=False,
                repo_root=repo_root,
                mid_build=lambda: (repo_root / "libs/runtime/module.py").write_text(
                    "value = 'uncommitted'\n"
                ),
                calls=calls,
                llm_serving_env=llm_serving_env,
            )

        assert str(raised.value) == (
            "uncommitted working-tree changes appeared while the e2e stack was "
            "being built:\n M libs/runtime/module.py\n"
            "the built images may not match HEAD; commit or discard them, "
            "then rerun"
        )
        base_version = f"0.1.dev1-g{base_sha[:9]}"
        identity = self._seeded_repo_identity(
            {
                "runtime": base_version,
                "gliner": base_version,
                "face_embed": base_version,
            },
            llm_serving=llm_serving,
        )
        assert calls["identity"] == [identity, identity]
        assert calls["helm"] == [_HELM_GET_VALUES] * (2 * helm_reads_per_identity)
        assert calls["stamp"] == []

    @pytest.mark.parametrize(
        ("started", "finished", "expected"),
        [
            (
                {"backend": "rocm", "chart_digest": "sha256:a"},
                {"backend": "rocm", "chart_digest": "sha256:a"},
                "",
            ),
            (
                {"backend": "rocm", "chart_digest": "sha256:a"},
                {"backend": "cuda", "chart_digest": "sha256:a"},
                "backend: 'rocm' -> 'cuda'",
            ),
            (
                {"image_tags": ("r:1", "d:1", "g:1")},
                {"image_tags": ["r:2", "d:1", "g:1"]},
                "image_tags: removed ('r:1',), added ('r:2',)",
            ),
            (
                {"image_tags": ("r:1", "d:1")},
                {"image_tags": ("d:1", "r:1")},
                "image_tags: ('r:1', 'd:1') -> ('d:1', 'r:1')",
            ),
            (
                {"set_overrides": {"a": "1", "b": "2"}},
                {"set_overrides": {"a": "1", "b": "3", "c": "4"}},
                "set_overrides: b='2' -> '3', c=None -> '4'",
            ),
            (
                {"backend": "rocm", "chart_digest": "sha256:a", "values_files": ("x",)},
                {"backend": "cuda", "chart_digest": "sha256:b", "values_files": ("y",)},
                "backend: 'rocm' -> 'cuda'; chart_digest: 'sha256:a' -> 'sha256:b'; "
                "values_files: removed ('x',), added ('y',)",
            ),
        ],
    )
    def test_deployment_identity_drift_names_every_changed_field(
        self, started, finished, expected
    ):
        assert (
            e2e_conftest._e2e_deployment_identity_drift(started, finished) == expected
        )

    def test_reusable_shared_cluster_has_no_lifecycle_mutations(self, monkeypatch):
        stack, calls = self._start_stack(
            monkeypatch,
            cluster_states=[
                {
                    "name": "cogniverse-e2e",
                    "servers_running": 1,
                    "servers_count": 1,
                }
            ],
            force_fresh=False,
        )
        stack.close()

        assert calls["start"] == []
        assert calls["create"] == []
        assert calls["deploy"] == []
        assert calls["stamp"] == []
        assert calls["delete"] == []
        assert calls["sandbox"] == [
            "host-gateway",
            ("sync", "k3d-cogniverse-e2e", True),
        ]

    def test_normally_created_shared_cluster_is_left_warm(self, monkeypatch):
        stack, calls = self._start_stack(
            monkeypatch, cluster_states=[], force_fresh=False
        )
        stack.close()

        assert calls["create"][0][0] == "cogniverse-e2e"
        assert calls["delete"] == []

    def test_fresh_created_shared_cluster_is_deleted_once(self, monkeypatch):
        stack, calls = self._start_stack(
            monkeypatch, cluster_states=[], force_fresh=True
        )
        assert calls["delete"] == []
        stack.close()

        assert calls["create"][0][0] == "cogniverse-e2e"
        assert calls["delete"] == ["cogniverse-e2e"]

    @pytest.mark.parametrize(
        ("force_fresh", "runtime_ready", "cluster_state", "reason"),
        [
            (False, False, "current-build", "is unhealthy"),
            (True, True, "current-build", "E2E_FRESH cannot replace"),
        ],
    )
    def test_existing_shared_cluster_is_never_deleted(
        self,
        monkeypatch,
        force_fresh,
        runtime_ready,
        cluster_state,
        reason,
    ):
        """A session may reject shared state, but it must never destroy it."""
        import cogniverse_cli.cluster as cluster_cli

        from tests.e2e.deployment import conftest as deployment_conftest

        deleted: list[str] = []
        monkeypatch.setattr(
            cluster_cli,
            "list_cluster_states",
            lambda: [
                {
                    "name": "cogniverse-e2e",
                    "servers_running": 1,
                    "servers_count": 1,
                }
            ],
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_e2e_cluster_state",
            lambda: (
                "stale"
                if cluster_state == "stale"
                else ("unhealthy" if not runtime_ready else "reusable"),
                "deployment identity changed"
                if cluster_state == "stale"
                else (
                    "runtime readiness failed at http://127.0.0.1:28000/health/live"
                    if not runtime_ready
                    else ""
                ),
            ),
        )
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: runtime_ready)
        monkeypatch.setattr(
            e2e_conftest, "_required_e2e_models_ready", lambda: (True, "")
        )
        monkeypatch.setattr(
            e2e_conftest, "_stop_dev_cluster_and_free_ports", lambda: None
        )
        monkeypatch.setattr(
            e2e_conftest,
            "_kubectl_e2e",
            lambda *args, **kwargs: type(
                "Result", (), {"returncode": 0, "stdout": "namespace/cogniverse"}
            )(),
        )
        monkeypatch.setattr(
            e2e_conftest.subprocess,
            "run",
            lambda *args, **kwargs: type(
                "Result",
                (),
                {"returncode": 0, "stdout": "cogniverse-e2e\n", "stderr": ""},
            )(),
        )
        if force_fresh:
            monkeypatch.setenv("E2E_FRESH", "1")
        else:
            monkeypatch.delenv("E2E_FRESH", raising=False)
        monkeypatch.setattr(
            deployment_conftest,
            "delete_test_cluster",
            lambda cluster_name: deleted.append(cluster_name),
        )
        monkeypatch.setattr(
            deployment_conftest,
            "create_test_cluster",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("cluster creation attempted")
            ),
        )
        monkeypatch.setattr(e2e_conftest, "_ensure_host_sandbox_gateway", lambda: None)
        monkeypatch.setattr(
            e2e_conftest,
            "_sync_sandbox_into_cluster",
            lambda kube_context, *, roll_runtime: (_ for _ in ()).throw(
                RuntimeError("cluster sync attempted")
            ),
        )

        boundaries = _stub_stack_boundaries(monkeypatch)
        request = _stack_request()
        stack = e2e_conftest.e2e_stack.__wrapped__(request, {})
        with pytest.raises(BaseException) as raised:
            next(stack)

        assert deleted == []
        from tests.e2e import run_lock

        assert boundaries == {
            "acquire": [run_lock.default_lock_path()],
            "release": [],
            "residency": [True],
            "hold_triggers": [],
            "release_triggers": [],
            "modal_warm": [True],
            "ingest_documents": [],
            "ingest_evaluation_corpus": [],
        }
        assert len(request.finalizers) == 1
        assert reason in str(raised.value)
        assert "k3d cluster delete cogniverse-e2e" in str(raised.value)

    def test_cluster_state_actions_are_pinned_for_every_state(self):
        """A stale cluster is repaired in place; it is never a delete."""
        states = ("reusable", "absent", "stale", "stopped", "unhealthy", "banana")

        assert {
            state: e2e_conftest._e2e_action_for_cluster_state(state) for state in states
        } == {
            "reusable": "reuse",
            "absent": "deploy",
            "stale": "deploy",
            "stopped": "fail",
            "unhealthy": "fail",
            "banana": "fail",
        }

    def test_deploy_refuses_a_dirty_tree_before_building(self, tmp_path):
        """The pre-build cleanliness gate reads the real ``git status`` of
        the repo it is handed: clean passes, an uncommitted edit refuses."""
        repo_root, _ = self._seed_git_repo(tmp_path)

        assert e2e_conftest._require_clean_e2e_worktree(repo_root) is None

        (repo_root / "libs/runtime/module.py").write_text("value = 'dirty'\n")
        with pytest.raises(RuntimeError) as raised:
            e2e_conftest._require_clean_e2e_worktree(repo_root)

        assert str(raised.value) == (
            "refusing to deploy from a dirty git tree; commit first "
            "(a WIP commit is fine, amend it later), then rerun"
        )

    def test_stopped_shared_cluster_is_started_then_reused(self, monkeypatch):
        """A stopped shared cluster resumes through the supported lifecycle."""
        import cogniverse_cli.cluster as cluster_cli

        from tests.e2e.deployment import conftest as deployment_conftest

        inspections: list[None] = []
        states = iter([("stopped", ""), ("reusable", "")])
        started: list[str] = []
        created: list[str] = []
        deleted: list[str] = []

        def cluster_state():
            inspections.append(None)
            return next(states)

        monkeypatch.delenv("E2E_FRESH", raising=False)
        monkeypatch.setattr(
            cluster_cli, "start_cluster", lambda name: started.append(name)
        )
        monkeypatch.setattr(e2e_conftest, "_e2e_cluster_state", cluster_state)
        monkeypatch.setattr(e2e_conftest, "runtime_available", lambda: True)
        monkeypatch.setattr(
            e2e_conftest, "_required_e2e_models_ready", lambda: (True, "")
        )
        monkeypatch.setattr(
            deployment_conftest,
            "create_test_cluster",
            lambda name, **kwargs: created.append(name),
        )
        monkeypatch.setattr(
            deployment_conftest,
            "delete_test_cluster",
            lambda name: deleted.append(name),
        )
        monkeypatch.setattr(
            deployment_conftest, "deploy_stack", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(
            e2e_conftest, "_stop_dev_cluster_and_free_ports", lambda: None
        )
        monkeypatch.setattr(e2e_conftest, "_ensure_stack_running", lambda: True)
        monkeypatch.setattr(e2e_conftest, "_stamp_e2e_deploy_state", lambda value: None)
        monkeypatch.setattr(e2e_conftest, "_restore_stale_cronworkflows", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_suspend_cronworkflows_for_session", list)
        monkeypatch.setattr(e2e_conftest, "_bootstrap_tenant_and_schemas", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_video", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_frame", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ingest_sample_audio", lambda: None)
        monkeypatch.setattr(e2e_conftest, "_ensure_host_sandbox_gateway", lambda: None)
        monkeypatch.setattr(
            e2e_conftest,
            "_sync_sandbox_into_cluster",
            lambda kube_context, *, roll_runtime: None,
        )
        monkeypatch.setattr(
            e2e_conftest, "_restore_cronworkflows", lambda cron_restore: None
        )

        boundaries = _stub_stack_boundaries(monkeypatch)
        request = _stack_request()
        stack = e2e_conftest.e2e_stack.__wrapped__(request, {})
        next(stack)
        stack.close()

        from tests.e2e import run_lock

        holder = session_trigger_holder(e2e_conftest._cron_session_token())
        assert boundaries == {
            "acquire": [run_lock.default_lock_path()],
            "release": [],
            "residency": [True],
            "hold_triggers": [(holder, SESSION_TRIGGER_HOLD_SECONDS)],
            "release_triggers": [holder],
            "modal_warm": [True],
            "ingest_documents": [True],
            "ingest_evaluation_corpus": [True],
        }
        assert len(request.finalizers) == 1

        assert inspections == [None, None]
        assert started == ["cogniverse-e2e"]
        assert created == []
        assert deleted == []

        from tests.e2e import run_lock

        holder = session_trigger_holder(e2e_conftest._cron_session_token())
        assert boundaries == {
            "acquire": [run_lock.default_lock_path()],
            "release": [],
            "residency": [True],
            "hold_triggers": [(holder, SESSION_TRIGGER_HOLD_SECONDS)],
            "release_triggers": [holder],
            "modal_warm": [True],
            "ingest_documents": [True],
            "ingest_evaluation_corpus": [True],
        }
        assert len(request.finalizers) == 1
        request.finalizers[0]()
        assert boundaries["release"] == [run_lock.default_lock_path()]

    def test_deployment_helper_refuses_to_replace_existing_cluster(self, monkeypatch):
        """The disposable helper may only delete a cluster it just created."""
        import cogniverse_cli.cluster as cluster_cli

        from tests.e2e.deployment import conftest as deployment_conftest

        commands: list[list[str]] = []
        monkeypatch.setattr(deployment_conftest, "_cluster_exists", lambda name: True)
        monkeypatch.setattr(
            deployment_conftest,
            "_cmd",
            lambda args, **kwargs: commands.append(args),
        )
        monkeypatch.setattr(
            cluster_cli,
            "create_cluster",
            lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("cluster creation attempted")
            ),
        )

        with pytest.raises(BaseException) as raised:
            deployment_conftest.create_test_cluster(
                deployment_conftest.CLUSTER_NAME,
                ports=[],
                share_host_storage=True,
            )

        assert commands == []
        assert (
            "Refusing to replace existing deployment-test cluster "
            "'cogniverse-deploy-test'"
        ) in str(raised.value)


class TestDeployDiskPreflight:
    """A deploy refuses to start on a host disk its image builds could push into Vespa's feed block."""

    @staticmethod
    def _disk(monkeypatch, used_fraction):
        from tests.e2e.deployment import conftest as deployment

        total = 1000 * 1024**3
        used = int(total * used_fraction)
        seen: list[Path] = []

        def disk_usage(path):
            seen.append(path)
            return SimpleNamespace(total=total, used=used, free=total - used)

        monkeypatch.setattr(deployment.shutil, "disk_usage", disk_usage)
        return deployment, seen

    def test_a_disk_at_the_limit_fails_naming_usage_and_the_prune(self, monkeypatch):
        deployment, seen = self._disk(monkeypatch, 0.87)

        with pytest.raises(RuntimeError) as raised:
            deployment.refuse_deploy_on_a_full_disk()

        assert seen == [Path("/var/lib")]
        assert str(raised.value) == (
            "host disk at /var/lib is 87.0% used (130 GiB free), within 5% of "
            "Vespa's 90% feed-block limit, so the deploy's image builds could "
            "push it into the block and the deployed runtime could not write "
            "to Vespa. Free space first, e.g. `docker builder prune -f`, then "
            "rerun."
        )

    def test_the_limit_is_five_points_below_vespas_feed_block(self, monkeypatch):
        from cogniverse_vespa import vespa_schema_manager
        from tests.e2e.deployment import conftest as deployment

        assert deployment.deploy_disk_limit() == 0.85
        monkeypatch.setattr(vespa_schema_manager, "FEED_BLOCK_DISK_LIMIT", 0.80)
        assert deployment.deploy_disk_limit() == 0.75

    def test_exactly_the_limit_is_refused(self, monkeypatch):
        deployment, _ = self._disk(monkeypatch, 0.85)

        with pytest.raises(RuntimeError, match="85.0% used"):
            deployment.refuse_deploy_on_a_full_disk()

    def test_a_disk_below_the_limit_deploys(self, monkeypatch):
        deployment, seen = self._disk(monkeypatch, 0.64)

        deployment.refuse_deploy_on_a_full_disk()

        assert seen == [Path("/var/lib")]

    def test_the_preflight_runs_before_any_build(self, monkeypatch):
        from tests.e2e.deployment import conftest as deployment

        self._disk(monkeypatch, 0.9)
        monkeypatch.setattr(
            deployment,
            "deployment_helm_inputs",
            lambda *args, **kwargs: pytest.fail("deploy inputs resolved"),
        )

        with pytest.raises(RuntimeError, match="90.0% used"):
            deployment.deploy_stack("cogniverse-e2e", "cogniverse")


class TestModalChatModelWarm:
    """The session holds a runner of the Modal chat model whose calls run
    under latency budgets a cold start cannot meet, and lets it go after."""

    @staticmethod
    def _record_cli(monkeypatch, returncode=0, stderr=""):
        commands: list[list[str]] = []

        def run(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(
                command, returncode, stdout="", stderr=stderr
            )

        monkeypatch.setattr(e2e_conftest.subprocess, "run", run)
        return commands

    @staticmethod
    def _serving(monkeypatch, mode):
        from tests.e2e.deployment import conftest as deployment

        monkeypatch.setattr(deployment, "e2e_llm_serving_mode", lambda: mode)

    @staticmethod
    def _cli(action):
        return [
            str(Path(e2e_conftest.sys.executable).with_name("cogniverse")),
            "inference",
            "modal",
            action,
            "vllm_llm_student",
        ]

    def test_modal_serving_warms_the_student(self, monkeypatch):
        self._serving(monkeypatch, LLM_SERVING_MODAL)
        commands = self._record_cli(monkeypatch)

        assert e2e_conftest._warm_modal_chat_models() is True
        assert commands == [self._cli("warm")]

    def test_local_serving_warms_nothing(self, monkeypatch):
        self._serving(monkeypatch, LLM_SERVING_LOCAL)
        commands = self._record_cli(monkeypatch)

        assert e2e_conftest._warm_modal_chat_models() is False
        assert commands == []

    def test_a_failed_warm_fails_the_session_naming_the_cause(self, monkeypatch):
        self._serving(monkeypatch, LLM_SERVING_MODAL)
        self._record_cli(monkeypatch, returncode=1, stderr="Token missing")

        with pytest.raises(pytest.fail.Exception) as raised:
            e2e_conftest._warm_modal_chat_models()

        assert str(raised.value) == (
            "Session pre-flight: warming the Modal chat models vllm_llm_student "
            "failed (exit 1): Token missing"
        )

    def test_release_returns_the_student_to_scale_to_zero(self, monkeypatch):
        commands = self._record_cli(monkeypatch)

        e2e_conftest._release_modal_chat_models()

        assert commands == [self._cli("release")]

    def test_a_failed_release_fails_the_teardown(self, monkeypatch):
        self._record_cli(monkeypatch, returncode=1, stderr="autoscaler update failed")

        with pytest.raises(pytest.fail.Exception) as raised:
            e2e_conftest._release_modal_chat_models()

        assert str(raised.value) == (
            "Session teardown: releasing the Modal chat models vllm_llm_student "
            "failed (exit 1): autoscaler update failed"
        )


class TestSidecarsEnabledOnlyBySet:
    """Image builds and tag overrides follow the enabled sidecars. A sidecar
    switched by ``--set`` alone must count, or it deploys on the chart's
    static tag, which no build produced."""

    _CHART_INFERENCE = {
        "inference": {
            "face_embed": {"enabled": False, "image": {"tag": "0.1.0"}},
            "colbert_pylate": {"enabled": True, "image": {"tag": "0.1.0"}},
            "code_colbert_pylate": {"enabled": True, "image": {"tag": "0.1.0"}},
        }
    }

    def _inputs(self, tmp_path, monkeypatch, extra_set):
        from tests.e2e.deployment import conftest as deployment

        repo_root, _ = TestSharedClusterOwnership._seed_git_repo(tmp_path)
        TestSharedClusterOwnership._commit_change(
            repo_root,
            "charts/cogniverse/values.yaml",
            yaml.safe_dump(self._CHART_INFERENCE),
            "chart sidecars",
        )
        monkeypatch.setattr(images_mod, "detect_torch_backend", lambda: "rocm")
        monkeypatch.setattr(deployment, "e2e_llm_serving_mode", lambda: "modal")
        inputs = deployment.deployment_helm_inputs(repo_root, extra_set=extra_set)
        return inputs, images_mod.dev_versions(repo_root)

    def test_a_sidecar_enabled_only_by_set_gets_its_dev_tag(
        self, tmp_path, monkeypatch
    ):
        inputs, versions = self._inputs(
            tmp_path, monkeypatch, {"inference.face_embed.enabled": "true"}
        )
        dev_tag = versions["face_embed"].replace("+", "-")

        overrides = inputs["helm_set_overrides"]
        assert overrides["inference.face_embed.enabled"] == "true"
        assert overrides["inference.face_embed.image.tag"] == dev_tag
        assert dev_tag != "0.1.0"
        assert f"cogniverse/face-embed:{dev_tag}" in inputs["image_tags"]

    def test_a_sidecar_disabled_only_by_set_is_neither_built_nor_pinned(
        self, tmp_path, monkeypatch
    ):
        inputs, _ = self._inputs(
            tmp_path, monkeypatch, {"inference.code_colbert_pylate.enabled": "false"}
        )

        overrides = inputs["helm_set_overrides"]
        assert "inference.code_colbert_pylate.image.tag" not in overrides
        # colbert_pylate shares the pylate image, so the image stays built.
        assert "inference.colbert_pylate.image.tag" in overrides

    def test_no_enablement_in_set_leaves_the_values_files_alone(
        self, tmp_path, monkeypatch
    ):
        inputs, _ = self._inputs(
            tmp_path, monkeypatch, {"runtime.sandbox.enabled": "true"}
        )

        assert inputs["image_values"] == inputs["helm_values"]
        assert "inference.face_embed.image.tag" not in inputs["helm_set_overrides"]


@pytest.mark.e2e
def test_conftest_helpers_self_check(phoenix_client_session):
    """One self-check covering every conftest-helper contract.

    Folded into a single function so it pays the e2e_stack autouse fixture
    cost (Vespa + Phoenix + runtime bootstrap) exactly once. The
    individual asserts below carry the failure messages.
    """
    # 1) unique_id shape: prefix + "_" + 8-char hex == len(prefix)+9.
    tid = unique_id("know_test")
    assert tid.startswith("know_test_"), tid
    assert len(tid) == len("know_test") + 1 + 8, (
        f"unique_id('know_test') length wrong: got {len(tid)} "
        f"(expected {len('know_test') + 1 + 8} = prefix(9) + '_'(1) + hex(8))"
    )
    hex_part = tid.split("_")[-1]
    assert len(hex_part) == 8 and all(c in "0123456789abcdef" for c in hex_part), (
        f"unique_id hex suffix malformed: {hex_part!r}"
    )

    # 2) _TEST_TENANT_PREFIXES is exactly legacy + new (order preserved).
    expected_prefixes = _LEGACY_PREFIXES + _NEW_PREFIXES
    assert _TEST_TENANT_PREFIXES == expected_prefixes, (
        f"_TEST_TENANT_PREFIXES drift: got {_TEST_TENANT_PREFIXES!r}, "
        f"expected {expected_prefixes!r}"
    )

    # 3) phoenix_client_session is a single instance — calling it again
    # via the fixture system would return the same object. We can at least
    # assert it has the get_spans_dataframe surface we depend on.
    assert hasattr(phoenix_client_session, "spans"), (
        "phoenix_client_session is missing .spans (PhoenixClient API change?)"
    )
    assert hasattr(phoenix_client_session.spans, "get_spans_dataframe"), (
        "phoenix_client_session.spans is missing get_spans_dataframe"
    )

    # 4) wait_for_span fault contract: Phoenix read failures must surface
    # with project/span context instead of returning None.
    from datetime import datetime, timedelta, timezone

    class _BoomSpans:
        def get_spans_dataframe(self, **kwargs):
            raise RuntimeError("phoenix unavailable")

    class _BoomClient:
        spans = _BoomSpans()

    started = time.monotonic()
    with pytest.raises(
        RuntimeError,
        match=(
            r"wait_for_span read failed while polling Phoenix: "
            r"project='cogniverse-know_selfcheck_read_failure' "
            r"span_name='cogniverse\.gateway' "
            r".*phoenix unavailable"
        ),
    ) as excinfo:
        wait_for_span(
            _BoomClient(),
            project="cogniverse-know_selfcheck_read_failure",
            span_name="cogniverse.gateway",
            start_time=datetime.now(timezone.utc) - timedelta(minutes=10),
            timeout_s=1.0,
            poll_interval_s=0.1,
        )
    message = str(excinfo.value)
    assert "wait_for_span read failed while polling Phoenix" in message
    assert "project='cogniverse-know_selfcheck_read_failure'" in message
    assert "span_name='cogniverse.gateway'" in message
    assert "phoenix unavailable" in message
    elapsed = time.monotonic() - started
    assert elapsed >= 1.0, (
        f"wait_for_span returned too early on read failure: elapsed={elapsed:.2f}s"
    )


def test_run_async_bounded_join_raises_timeout_error_with_context(monkeypatch):
    """A never-completing coroutine must surface as a loud TimeoutError,
    never as an unbounded Thread.join that freezes the caller."""
    monkeypatch.setattr(e2e_conftest, "RUN_ASYNC_TIMEOUT_S", 1.0, raising=False)

    async def _never_completes():
        await asyncio.Event().wait()

    outcome: dict = {}

    def _call():
        try:
            e2e_conftest.run_async(_never_completes())
        except BaseException as exc:  # noqa: BLE001 - assertions inspect it
            outcome["error"] = exc
        else:
            outcome["returned"] = True

    caller = threading.Thread(target=_call, daemon=True)
    caller.start()
    caller.join(timeout=15.0)
    assert not caller.is_alive(), (
        "timed out waiting: run_async blocked its caller for >15s on a "
        "never-completing coroutine (unbounded Thread.join)"
    )
    err = outcome.get("error")
    assert isinstance(err, TimeoutError), f"expected TimeoutError, got {outcome!r}"
    assert str(err) == (
        f"run_async: coroutine {_never_completes.__qualname__!r} did not "
        f"complete within 1s; abandoning its daemon worker thread"
    )


def test_tenant_sweep_budget_bounds_a_hung_delete(capsys):
    """One hung delete must not block session teardown past the budget;
    the sweep must report exactly what it left behind."""
    release = threading.Event()

    def _hang_until_released(tid: str) -> None:
        release.wait()

    outcome: dict = {}

    def _call():
        e2e_conftest._sweep_tenant_deletes(
            {"del_hang_a", "del_hang_b"}, budget_s=1.0, delete_one=_hang_until_released
        )
        outcome["returned"] = True

    caller = threading.Thread(target=_call, daemon=True)
    caller.start()
    try:
        caller.join(timeout=15.0)
        assert not caller.is_alive(), (
            "timed out waiting: tenant sweep blocked >15s past its 1s budget "
            "on a hung delete (unbounded as_completed wait)"
        )
        assert outcome.get("returned") is True
    finally:
        release.set()
    out = capsys.readouterr().out
    assert (
        "Tenant cleanup budget exhausted after 1s with 2 deletes still "
        "pending; remainder left for next run"
    ) in out


def test_report_collector_hard_cap_reports_dropped_operations():
    collector = e2e_conftest.E2EReportCollector()
    collector.MAX_OPERATIONS = 10
    collector.start_test("tests/e2e/test_x.py::TestCap::test_y")
    for i in range(15):
        collector.record_browser_op("click_top_tab", f"tab-{i}", elapsed_ms=2.0)

    assert len(collector.operations) == 10
    assert [op["request"]["target"] for op in collector.operations] == [
        f"tab-{i}" for i in range(10)
    ]
    assert collector.operations_dropped == 5

    report = collector._build_report()
    assert report["summary"]["total_http_operations"] == 10
    assert report["summary"]["operations_dropped"] == 5

    md = collector._render_markdown(report)
    assert (
        "**OPERATION LOG TRUNCATED**: 5 operations dropped after cap of 10; "
        "per-test operation tables are incomplete." in md
    )


def test_report_collector_cap_is_exact_under_concurrent_appends():
    collector = e2e_conftest.E2EReportCollector()
    collector.MAX_OPERATIONS = 100
    collector.start_test("tests/e2e/test_x.py::test_concurrent")
    n_threads, per_thread = 8, 50
    barrier = threading.Barrier(n_threads)

    def _worker(k: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            collector.record_browser_op("click_sub_tab", f"t{k}-{i}", elapsed_ms=0.1)

    threads = [threading.Thread(target=_worker, args=(k,)) for k in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not any(t.is_alive() for t in threads), "worker threads still alive"
    assert len(collector.operations) == 100
    assert collector.operations_dropped == 300


def _rocm_release_documents():
    from tests.e2e.deployment.conftest import _render_release

    repo_root = Path(__file__).resolve().parents[2]
    chart = repo_root / "charts" / "cogniverse"
    return _render_release(
        repo_root,
        [
            chart / "values.k3s.yaml",
            chart / "values.rocm.yaml",
            chart / "values.modal-llm.yaml",
        ],
        {"runtime.qualityMonitor.tenantId": "t"},
    )


def test_deploy_timeout_outlives_the_rollout_the_chart_declares():
    """helm must not give up while the chart still expects to be rolling.

    values.rocm.yaml paces sidecar startup by position in a sequence, so the
    tail of the chain declares a progressDeadlineSeconds far past any single
    model's load. The budget is taken from the render, not restated.
    """
    from tests.e2e.deployment.conftest import rollout_timeout_minutes

    documents = _rocm_release_documents()
    declared = [
        int(d["spec"]["progressDeadlineSeconds"])
        for d in documents
        if d.get("kind") == "Deployment" and d["spec"].get("progressDeadlineSeconds")
    ]
    assert declared, "the chart declared no rollout deadline to derive from"

    allowed_seconds = rollout_timeout_minutes(documents) * 60
    assert allowed_seconds > max(declared), (
        f"helm is allowed {allowed_seconds}s but the chart's slowest rollout "
        f"declares {max(declared)}s, so helm gives up first"
    )


def test_deploy_timeout_tracks_a_longer_pacing_chain():
    """The timeout follows the chart rather than restating a number.

    A pin on today's 76m would still pass if the sequence grew and the deploy
    kept giving up early, so drive a longer deadline through and require the
    derived budget to move with it.
    """
    from tests.e2e.deployment.conftest import rollout_timeout_minutes

    documents = _rocm_release_documents()
    baseline = rollout_timeout_minutes(documents)

    stretched = copy.deepcopy(documents)
    for document in stretched:
        if document.get("kind") == "Deployment" and document["spec"].get(
            "progressDeadlineSeconds"
        ):
            document["spec"]["progressDeadlineSeconds"] = 9000
            break

    assert rollout_timeout_minutes(stretched) > baseline, (
        "a longer declared rollout did not widen the deploy timeout, so the "
        "budget is not actually derived from the chart"
    )
