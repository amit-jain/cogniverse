"""A live-test session leaves a release alone when a deploy would change nothing.

The real chart is installed through real helm into a Kubernetes API server
this module owns, the way an operator deploys it: the session's overlays and
overrides plus the operator's own values. The release is then read back and
compared with what this checkout renders.

Two session inputs cannot exist here and are fixed below: the host's OpenShell
gateway registration and the k3d docker network's gateway address.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from tests.e2e import inference
from tests.e2e import release as release_module
from tests.e2e.collection import tests_needing_shipped_settings
from tests.e2e.release import (
    ReleaseUnreadableError,
    read_live_release,
    read_live_workloads,
    render_release,
    session_inputs,
    session_reuse_problems,
    stale_cluster_state,
    stored_chart_files,
)
from tests.utils.k8s_api_server import (
    _kubectl,
    start_k8s_api_server,
    stop_k8s_api_server,
)
from tests.utils.vllm_sidecar import _free_port

pytest_plugins = ["pytester"]

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "charts" / "cogniverse"
CONTEXT = "default"
NAMESPACE = release_module.NAMESPACE
RELEASE = release_module.RELEASE

# What an operator runs the cluster with, on top of the shipped overlays.
OPERATOR_VALUES = {
    "runtime": {
        "resources": {"limits": {"memory": "5Gi"}, "requests": {"memory": "5Gi"}},
        "qualityMonitor": {"tenantId": "bench:public"},
    },
    "inference": {
        "vllm_llm_teacher": {
            "externalUrl": "http://172.21.0.1:28450",
            "trainingOnly": True,
        }
    },
}

RUNTIME = ("Deployment", "cogniverse-runtime")
QUALITY_MONITOR = ("Deployment", "cogniverse-quality-monitor")
ASR = ("Deployment", "cogniverse-vllm-asr")

# The chart's hook Jobs: kept by helm apart from the manifest, and part of
# what a deploy would apply.
EXPECTED_HOOKS = [
    "Job cogniverse-minio-bucket-bootstrap",
    "Job cogniverse-open-corpus-mirror",
    "Job cogniverse-schema-deployment",
]


def _helm(*args: str, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["helm", "--kube-context", CONTEXT, "-n", NAMESPACE, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _serve_rendered_kinds(kubeconfig: Path, rendered: dict) -> None:
    """Define every rendered kind the bare API server does not serve."""
    for api_version, kind in sorted({(key[0], key[1]) for key in rendered}):
        if "/" not in api_version:
            continue
        group, version = api_version.split("/")
        served = _kubectl(kubeconfig, "get", "--raw", f"/apis/{api_version}")
        if served.returncode == 0 and kind in {
            resource["kind"] for resource in json.loads(served.stdout)["resources"]
        }:
            continue
        plural = f"{kind.lower()}s"
        definition = {
            "apiVersion": "apiextensions.k8s.io/v1",
            "kind": "CustomResourceDefinition",
            "metadata": {"name": f"{plural}.{group}"},
            "spec": {
                "group": group,
                "names": {"kind": kind, "plural": plural, "singular": kind.lower()},
                "scope": "Cluster" if kind.startswith("Cluster") else "Namespaced",
                "versions": [
                    {
                        "name": version,
                        "served": True,
                        "storage": True,
                        "schema": {
                            "openAPIV3Schema": {
                                "type": "object",
                                "x-kubernetes-preserve-unknown-fields": True,
                            }
                        },
                    }
                ],
            },
        }
        applied = _kubectl(
            kubeconfig, "apply", "-f", "-", input_text=json.dumps(definition)
        )
        assert applied.returncode == 0, applied.stderr
        established = _kubectl(
            kubeconfig,
            "wait",
            "--for=condition=Established",
            f"crd/{plural}.{group}",
            "--timeout=60s",
            timeout=70,
        )
        assert established.returncode == 0, established.stderr


def _unsettled(kubeconfig: Path) -> list[str]:
    listed = json.loads(
        _kubectl(
            kubeconfig, "-n", NAMESPACE, "get", "deployments,statefulsets", "-o", "json"
        ).stdout
    )
    return sorted(
        f"{item['kind']} {item['metadata']['name']}"
        for item in listed["items"]
        if item.get("status", {}).get("observedGeneration")
        != item["metadata"]["generation"]
        or item["status"].get("replicas", 0) != item["spec"].get("replicas", 1)
        or item["status"].get("updatedReplicas", 0) != item["spec"].get("replicas", 1)
    )


def _await_settled(kubeconfig: Path, timeout_s: float = 180) -> None:
    """Wait until the controllers have acted on every workload's current spec."""
    deadline = time.monotonic() + timeout_s
    while True:
        unsettled = _unsettled(kubeconfig)
        if not unsettled:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"workloads never settled: {unsettled}")
        time.sleep(1)


@pytest.fixture(scope="module")
def operator_release(tmp_path_factory):
    """The chart installed with the session's inputs plus an operator's values."""
    work = tmp_path_factory.mktemp("release-reuse")
    # The chart's k3s overlay publishes NodePorts the way the k3d cluster is
    # created to allow (``cogniverse_cli.cluster``).
    server = start_k8s_api_server(
        work, api_server_args=("service-node-port-range=1-65535",)
    )
    kubeconfig = Path(server["kubeconfig"])
    kubeconfig.chmod(0o600)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KUBECONFIG", str(kubeconfig))
        patch.setenv("COGNIVERSE_TORCH_BACKEND", "rocm")
        patch.delenv("COGNIVERSE_LLM_SERVING", raising=False)
        patch.setattr(inference, "_e2e_docker_network_gateway_ip", lambda: "172.20.0.1")
        patch.setattr(inference, "e2e_gateway_metadata", lambda: {})
        patch.setattr(
            "cogniverse_cli.sandbox.pod_gateway_endpoint",
            lambda metadata: "https://host.docker.internal:28080",
        )
        try:
            overlays, set_overrides = session_inputs(
                inference._e2e_deployment_overrides()
            )
            operator_values = work / "operator-values.yaml"
            operator_values.write_text(yaml.safe_dump(OPERATOR_VALUES))
            install_sets = set_overrides(operator_values)
            _serve_rendered_kinds(
                kubeconfig,
                render_release(CHART, [*overlays, operator_values], install_sets),
            )
            command = ["install", RELEASE, str(CHART), "--no-hooks"]
            for values in [*overlays, operator_values]:
                command.extend(["-f", str(values)])
            for key, value in install_sets.items():
                command.extend(["--set", f"{key}={value}"])
            installed = _helm(*command)
            assert installed.returncode == 0, installed.stderr
            _await_settled(kubeconfig)
            yield {
                "kubeconfig": kubeconfig,
                "overlays": overlays,
                "set_overrides": set_overrides,
                "work": work,
            }
        finally:
            stop_k8s_api_server(server["container"])


def _problems(operator_release, set_overrides=None) -> list[str]:
    return session_reuse_problems(
        CONTEXT,
        overlays=operator_release["overlays"],
        set_overrides=set_overrides or operator_release["set_overrides"],
    )


def _recorded_values(operator_release, release, name: str) -> Path:
    recorded = operator_release["work"] / name
    recorded.write_text(yaml.safe_dump(release.supplied_values))
    return recorded


class TestReleaseRead:
    def test_reads_the_status_values_objects_and_stored_overlays(
        self, operator_release
    ):
        release = read_live_release(CONTEXT)
        status = json.loads(_helm("status", RELEASE, "-o", "json").stdout)

        assert (release.status, release.revision) == ("deployed", status["version"])
        assert release.supplied_values["runtime"]["resources"] == {
            "limits": {"cpu": "16", "memory": "5Gi"},
            "requests": {"cpu": "2", "memory": "5Gi"},
        }
        assert release.supplied_values["messaging"]["enabled"] is True
        assert release.supplied_values["inference"]["vllm_llm_teacher"][
            "externalUrl"
        ] == ("http://172.21.0.1:28450")
        for overlay in operator_release["overlays"]:
            assert (
                release.chart_files[overlay.relative_to(CHART).as_posix()]
                == overlay.read_bytes()
            )
        recorded = _recorded_values(operator_release, release, "read-values.yaml")
        rendered = render_release(
            CHART,
            [*operator_release["overlays"], recorded],
            operator_release["set_overrides"](recorded),
        )
        assert set(release.objects) == set(rendered)
        hooks = sorted(
            f"{key[1]} {key[3]}"
            for key, document in release.objects.items()
            if "helm.sh/hook" in document["metadata"].get("annotations", {})
        )
        assert hooks == EXPECTED_HOOKS

    def test_a_namespace_without_the_release_reads_as_none(
        self, operator_release, monkeypatch
    ):
        monkeypatch.setattr(release_module, "NAMESPACE", "default")

        assert read_live_release(CONTEXT) is None
        assert _problems(operator_release) == ["no release is installed"]

    def test_stored_chart_files_keep_newlines_and_empty_files(self):
        assert stored_chart_files(b"a.yaml\n3\nx\ny\nfiles/b\n0\n\n") == {
            "a.yaml": b"x\ny",
            "files/b": b"",
        }


class TestReuseDecision:
    def test_a_release_holding_the_session_values_needs_no_deploy(
        self, operator_release
    ):
        assert _problems(operator_release) == []

    def test_a_workload_the_operator_holds_at_zero_stays_held(self, operator_release):
        kubeconfig = operator_release["kubeconfig"]
        name = QUALITY_MONITOR[1]
        try:
            scaled = _kubectl(
                kubeconfig,
                "-n",
                NAMESPACE,
                "scale",
                f"deployment/{name}",
                "--replicas=0",
            )
            assert scaled.returncode == 0, scaled.stderr
            _await_settled(kubeconfig)

            assert _problems(operator_release) == []
            assert (
                read_live_workloads(CONTEXT)[QUALITY_MONITOR]["spec"]["replicas"] == 0
            )
        finally:
            _kubectl(
                kubeconfig,
                "-n",
                NAMESPACE,
                "scale",
                f"deployment/{name}",
                "--replicas=1",
            )
            _await_settled(kubeconfig)

    def test_a_session_override_the_release_lacks_is_named(self, operator_release):
        def with_another_probe_delay(recorded):
            return {
                **operator_release["set_overrides"](recorded),
                "inference.vllm_asr.livenessProbe.initialDelaySeconds": "1777",
            }

        assert _problems(operator_release, with_another_probe_delay) == [
            "Deployment cogniverse-vllm-asr differs at "
            "spec.template.spec.containers[0].livenessProbe.initialDelaySeconds"
        ]

    def test_another_checkouts_image_is_named(self, operator_release):
        def with_another_image(recorded):
            return {
                **operator_release["set_overrides"](recorded),
                "web.image.tag": "another-checkout",
            }

        assert _problems(operator_release, with_another_image) == [
            "Deployment cogniverse-web differs at "
            "spec.template.spec.containers[0].image",
            "Deployment cogniverse-web runs other images than this checkout renders",
        ]

    def _problems_for_chart_copy(self, operator_release, tmp_path, edit) -> list[str]:
        """The decision for a checkout whose ``values.k3s.yaml`` was edited."""
        chart = tmp_path / "cogniverse"
        shutil.copytree(CHART, chart)
        edit(chart / "values.k3s.yaml")
        return session_reuse_problems(
            CONTEXT,
            overlays=[
                chart / overlay.relative_to(CHART)
                for overlay in operator_release["overlays"]
            ],
            set_overrides=operator_release["set_overrides"],
            chart=chart,
        )

    def test_an_overlay_edited_since_the_install_is_named(
        self, operator_release, tmp_path
    ):
        """The release's merged values still carry the overlay's old value, so
        the render alone agrees with the release."""

        def edit(overlay: Path) -> None:
            values = yaml.safe_load(overlay.read_text())
            values["vespa"]["resources"]["limits"]["memory"] = "24Gi"
            overlay.write_text(yaml.safe_dump(values))

        assert self._problems_for_chart_copy(operator_release, tmp_path, edit) == [
            "values.k3s.yaml changed since the release was installed"
        ]

    def test_an_overlay_whose_comments_alone_changed_is_the_same(
        self, operator_release, tmp_path
    ):
        def edit(overlay: Path) -> None:
            overlay.write_text(overlay.read_text() + "\n# a note\n")

        assert self._problems_for_chart_copy(operator_release, tmp_path, edit) == []

    def test_a_chart_that_refuses_the_release_values_is_named(self, operator_release):
        """A checkout whose chart added a requirement the release's values do
        not meet cannot be what the release runs."""

        def without_a_monitor_tenant(recorded):
            return {
                **operator_release["set_overrides"](recorded),
                "runtime.qualityMonitor.tenantId": "",
            }

        (problem,) = _problems(operator_release, without_a_monitor_tenant)

        prefix = (
            "this checkout's chart does not render over the release's values: "
            "execution error at (cogniverse/templates/all-resources.yaml:"
        )
        assert problem[: len(prefix)] == prefix
        assert problem.split("): ", 1)[1] == (
            "runtime.qualityMonitor.tenantId must be set when "
            "qualityMonitor.enabled=true (e.g. via values.k3s.yaml for the local "
            "stack)"
        )

    def test_an_overlay_the_release_never_had_is_named(self, operator_release):
        release = dataclasses.replace(
            read_live_release(CONTEXT),
            chart_files={},
        )
        overlays = operator_release["overlays"]

        assert release_module.changed_overlays(release, CHART, overlays) == [
            f"{overlay.relative_to(CHART).as_posix()} is not in the chart the "
            "release was installed from"
            for overlay in overlays
        ]


class TestLiveWorkloads:
    def _restore(self, kubeconfig: Path, *patch_args: str) -> None:
        restored = _kubectl(kubeconfig, "-n", NAMESPACE, *patch_args)
        assert restored.returncode == 0, restored.stderr
        _await_settled(kubeconfig)

    def test_a_workload_on_another_image_is_named(self, operator_release):
        kubeconfig = operator_release["kubeconfig"]
        name = RUNTIME[1]
        released = read_live_workloads(CONTEXT)[RUNTIME]["spec"]["template"]["spec"][
            "containers"
        ][0]
        try:
            changed = _kubectl(
                kubeconfig,
                "-n",
                NAMESPACE,
                "set",
                "image",
                f"deployment/{name}",
                f"{released['name']}=cogniverse/runtime:another-checkout",
            )
            assert changed.returncode == 0, changed.stderr

            assert _problems(operator_release) == [
                "Deployment cogniverse-runtime runs other images than this checkout "
                "renders"
            ]
        finally:
            self._restore(
                kubeconfig,
                "set",
                "image",
                f"deployment/{name}",
                f"{released['name']}={released['image']}",
            )

    def test_a_workload_whose_pods_are_not_yet_replaced_is_named(
        self, operator_release
    ):
        """A paused rollout holds the state every rollout passes through: the
        pod template changed and the pods are still the old ones."""
        kubeconfig = operator_release["kubeconfig"]
        name = RUNTIME[1]
        annotate = '{"spec":{"template":{"metadata":{"annotations":{"rolled":%s}}}}}'

        def kubectl(*args: str) -> None:
            done = _kubectl(kubeconfig, "-n", NAMESPACE, *args)
            assert done.returncode == 0, done.stderr

        try:
            kubectl("rollout", "pause", f"deployment/{name}")
            kubectl("patch", f"deployment/{name}", "-p", annotate % '"yes"')
            deadline = time.monotonic() + 60
            while _unsettled(kubeconfig) != [f"Deployment {name}"]:
                assert time.monotonic() < deadline, _unsettled(kubeconfig)
                time.sleep(0.5)

            assert _problems(operator_release) == [
                "Deployment cogniverse-runtime is still rolling out"
            ]
        finally:
            kubectl("patch", f"deployment/{name}", "-p", annotate % "null")
            kubectl("rollout", "resume", f"deployment/{name}")
            _await_settled(kubeconfig)
        assert _problems(operator_release) == []

    def test_a_rendered_workload_missing_from_the_cluster_is_named(
        self, operator_release
    ):
        release = read_live_release(CONTEXT)
        workloads = read_live_workloads(CONTEXT)
        del workloads[ASR]

        assert release_module.workload_differences(release.objects, workloads) == [
            "Deployment cogniverse-vllm-asr is not in the cluster"
        ]


class TestUnreadableRelease:
    def _kubeconfig_for(self, operator_release, tmp_path, port: int) -> Path:
        """The module's kubeconfig aimed at another local port."""
        config = yaml.safe_load(operator_release["kubeconfig"].read_text())
        config["clusters"][0]["cluster"]["server"] = f"https://127.0.0.1:{port}"
        path = tmp_path / "kubeconfig.yaml"
        path.write_text(yaml.safe_dump(config))
        path.chmod(0o600)
        return path

    def test_a_dead_api_server_raises_with_the_command_and_cause(
        self, operator_release, tmp_path, monkeypatch
    ):
        port = _free_port()
        monkeypatch.setenv(
            "KUBECONFIG", str(self._kubeconfig_for(operator_release, tmp_path, port))
        )

        with pytest.raises(ReleaseUnreadableError) as raised:
            read_live_release(CONTEXT)

        assert str(raised.value) == (
            "helm --kube-context default -n cogniverse list exited 1: "
            "Error: Kubernetes cluster unreachable: Get "
            f'"https://127.0.0.1:{port}/version": dial tcp 127.0.0.1:{port}: '
            "connect: connection refused"
        )

    def test_a_dead_api_server_makes_the_cluster_unhealthy_not_reusable(
        self, operator_release, tmp_path, monkeypatch
    ):
        port = _free_port()
        monkeypatch.setenv(
            "KUBECONFIG", str(self._kubeconfig_for(operator_release, tmp_path, port))
        )

        assert stale_cluster_state(
            "deployment identity changed",
            shipped_settings_tests=(),
            reuse_problems=lambda: _problems(operator_release),
        ) == (
            "unhealthy",
            "the Helm release could not be read: "
            "helm --kube-context default -n cogniverse list exited 1: "
            "Error: Kubernetes cluster unreachable: Get "
            f'"https://127.0.0.1:{port}/version": dial tcp 127.0.0.1:{port}: '
            "connect: connection refused",
        )

    def test_a_hung_api_server_raises_at_the_command_timeout(
        self, operator_release, tmp_path, monkeypatch
    ):
        silent = socket.socket()
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        port = silent.getsockname()[1]
        monkeypatch.setenv(
            "KUBECONFIG", str(self._kubeconfig_for(operator_release, tmp_path, port))
        )
        monkeypatch.setattr(release_module, "COMMAND_TIMEOUT_S", 3)
        started = time.monotonic()
        try:
            with pytest.raises(ReleaseUnreadableError) as raised:
                read_live_release(CONTEXT)
        finally:
            silent.close()

        assert str(raised.value).startswith(
            "helm --kube-context default -n cogniverse list: Command "
        )
        assert str(raised.value).endswith(" timed out after 3 seconds")
        assert time.monotonic() - started < 10

    def test_an_unknown_context_raises(self, operator_release):
        with pytest.raises(ReleaseUnreadableError) as raised:
            read_live_release("absent")

        assert str(raised.value) == (
            "helm --kube-context absent -n cogniverse list exited 1: "
            'Error: Kubernetes cluster unreachable: context "absent" does not exist'
        )

    def test_a_release_upgraded_during_the_read_raises(
        self, operator_release, monkeypatch
    ):
        """The read spans several helm calls; an upgrade landing between them
        would pair one revision's values with another's manifest."""
        before = read_live_release(CONTEXT).revision
        real_helm = release_module._helm
        upgrades: list[int] = []

        def upgrading_after_the_manifest(kube_context, *args):
            output = real_helm(kube_context, *args)
            if args[:2] == ("get", "manifest"):
                upgraded = _helm(
                    "upgrade", RELEASE, str(CHART), "--reuse-values", "--no-hooks"
                )
                upgrades.append(upgraded.returncode)
            return output

        monkeypatch.setattr(release_module, "_helm", upgrading_after_the_manifest)
        try:
            with pytest.raises(ReleaseUnreadableError) as raised:
                read_live_release(CONTEXT)
        finally:
            monkeypatch.setattr(release_module, "_helm", real_helm)
            _await_settled(operator_release["kubeconfig"])

        assert upgrades == [0]
        assert str(raised.value) == (
            "release cogniverse changed while it was being read "
            f"(was revision {before}, deployed)"
        )
        assert read_live_release(CONTEXT).revision == before + 1
        assert _problems(operator_release) == []

    def test_concurrent_reads_of_one_release_agree(self, operator_release):
        barrier = threading.Barrier(4)
        results: list = []

        def read() -> None:
            barrier.wait(timeout=30)
            try:
                results.append(read_live_release(CONTEXT))
            except Exception as exc:  # surfaced by the equality below
                results.append(exc)

        threads = [threading.Thread(target=read) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=300)

        assert results == [read_live_release(CONTEXT)] * 4

    def test_a_failed_upgrade_is_not_reused(self, operator_release):
        kubeconfig = operator_release["kubeconfig"]
        failed = _helm(
            "upgrade",
            RELEASE,
            str(CHART),
            "--reuse-values",
            "--no-hooks",
            "--set",
            "runtime.resources.limits.memory=not-a-quantity",
        )
        try:
            assert failed.returncode == 1, failed.stdout

            assert _problems(operator_release) == [
                "the release is failed, not deployed"
            ]
        finally:
            rolled_back = _helm("rollback", RELEASE, "--no-hooks")
            assert rolled_back.returncode == 0, rolled_back.stderr
            _await_settled(kubeconfig)
        assert _problems(operator_release) == []

    def test_a_cut_off_chart_file_listing_raises(self):
        with pytest.raises(ReleaseUnreadableError) as raised:
            stored_chart_files(b"values.k3s.yaml\n10\nabc\n")

        assert str(raised.value) == (
            "stored chart file 'values.k3s.yaml' does not end after 10 bytes"
        )

    def test_an_unframed_chart_file_listing_raises(self):
        with pytest.raises(ReleaseUnreadableError) as raised:
            stored_chart_files(b"Error: no template\n")

        assert str(raised.value) == "stored chart files are not framed at byte 0"


class TestTestsNeedingShippedSettings:
    def test_marked_tests_are_named_in_selection_order(self, pytester):
        items = pytester.getitems(
            """
            import pytest

            def test_plain():
                pass

            @pytest.mark.needs_shipped_settings("a running quality monitor")
            def test_marked():
                pass

            @pytest.mark.needs_shipped_settings("the shipped runner memory")
            class TestMarkedClass:
                def test_inside(self):
                    pass
            """
        )

        assert tests_needing_shipped_settings(items) == (
            "test_marked_tests_are_named_in_selection_order.py::test_marked",
            "test_marked_tests_are_named_in_selection_order.py::"
            "TestMarkedClass::test_inside",
        )

    def test_a_marker_that_names_no_need_is_refused(self, pytester):
        items = pytester.getitems(
            """
            import pytest

            @pytest.mark.needs_shipped_settings
            def test_marked():
                pass
            """
        )

        with pytest.raises(pytest.UsageError) as raised:
            tests_needing_shipped_settings(items)

        assert str(raised.value) == (
            "needs_shipped_settings must name what the test needs of them"
        )

    def test_marked_tests_get_a_deploy_without_the_release_being_read(self):
        reads: list[str] = []

        assert stale_cluster_state(
            "deployment identity changed",
            shipped_settings_tests=(
                "tests/e2e/a.py::test_one",
                "tests/e2e/b.py::test_two",
            ),
            reuse_problems=lambda: reads.append("read") or [],
        ) == (
            "stale",
            "deployment identity changed; 2 selected tests need the shipped "
            "settings, first tests/e2e/a.py::test_one",
        )
        assert reads == []

    def test_differences_are_carried_into_the_stale_detail(self):
        assert stale_cluster_state(
            "deployment identity changed",
            shipped_settings_tests=(),
            reuse_problems=lambda: ["first difference", "second difference"],
        ) == (
            "stale",
            "deployment identity changed; first difference; second difference",
        )

    def test_no_difference_is_reusable(self):
        assert stale_cluster_state(
            "deployment identity changed",
            shipped_settings_tests=(),
            reuse_problems=list,
        ) == ("reusable", "")


def test_chart_validation_fires_on_the_session_modules_this_suite_drives():
    workflow = yaml.safe_load(
        (REPO / ".github" / "workflows" / "chart-validation.yml").read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    sources = sorted(
        str(Path(sys.modules[name].__file__).resolve().relative_to(REPO))
        for name in {
            release_module.__name__,
            tests_needing_shipped_settings.__module__,
            inference.__name__,
            "tests.e2e.deployment.conftest",
            start_k8s_api_server.__module__,
            "cogniverse_cli.config",
            "cogniverse_cli.images",
        }
    )

    for trigger in ("push", "pull_request"):
        assert [
            path for path in sources if path not in triggers[trigger]["paths"]
        ] == []
