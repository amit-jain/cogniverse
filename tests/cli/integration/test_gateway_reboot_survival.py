"""The host OpenShell gateway comes back on its own after its process dies.

``ensure_host_gateway`` drives a real ``openshell gateway start`` for a
gateway this module owns, in a private ``HOME``/``XDG_CONFIG_HOME``, so the
host's own registrations and its live gateway are never touched. The reboot is
reproduced by terminating the container's init from inside: Docker treats that
exit the same as one at daemon shutdown (not a manual stop), so it applies the
container's restart policy exactly as it does on boot.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path

import pytest
from cogniverse_cli import sandbox as sandbox_mod

from tests.utils.host_limits import (
    inotify_cap,
    inotify_in_use,
    inotify_preflight_message,
)

pytestmark = [pytest.mark.integration]

GATEWAY_NAME = "cogniverse-reboot-gw"
GATEWAY_PORT = 19093
CONTAINER = f"openshell-cluster-{GATEWAY_NAME}"

# The container healthcheck's own give-up bound: a 20s start period plus 60
# retries 5s apart.
GATEWAY_RECOVERY_TIMEOUT_S = 320


def _docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def _inspect(fmt: str) -> str:
    result = _docker("inspect", "--format", fmt, CONTAINER)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _remove_docker_state() -> None:
    _docker("rm", "-f", CONTAINER)
    _docker("volume", "rm", "-f", CONTAINER)
    _docker("network", "rm", CONTAINER)


def _mtls_dir(home: Path) -> Path:
    return home / ".config" / "openshell" / "gateways" / GATEWAY_NAME / "mtls"


def _client_cert_digests(home: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((_mtls_dir(home) / name).read_bytes()).hexdigest()
        for name in ("ca.crt", "tls.crt", "tls.key")
    }


def _served_cert_digest(home: Path) -> str:
    """SHA-256 of the certificate the gateway presents to an mTLS client
    holding this module's client certificate."""
    mtls = _mtls_dir(home)
    context = ssl.create_default_context(cafile=str(mtls / "ca.crt"))
    context.load_cert_chain(str(mtls / "tls.crt"), str(mtls / "tls.key"))
    context.set_alpn_protocols(["h2"])
    with socket.create_connection(("127.0.0.1", GATEWAY_PORT), timeout=10) as raw:
        with context.wrap_socket(raw, server_hostname="127.0.0.1") as tls:
            return hashlib.sha256(tls.getpeercert(binary_form=True)).hexdigest()


def _sandbox_list(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["openshell", "sandbox", "list"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=env,
    )


@pytest.fixture(scope="module")
def gateway_env(tmp_path_factory):
    """Run the CLI's gateway bootstrap for this module's own gateway.

    ``HOME`` and ``XDG_CONFIG_HOME`` point at a private root so both the
    OpenShell CLI and ``cogniverse_cli.sandbox`` resolve this gateway as the
    active one; the host's ``~/.config/openshell`` is never read or written.
    """
    shortfall = inotify_preflight_message(cap=inotify_cap(), in_use=inotify_in_use())
    if shortfall is not None:
        pytest.fail(shortfall, pytrace=False)
    home = tmp_path_factory.mktemp("openshell-home")
    env = {
        **os.environ,
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "OPENSHELL_GATEWAY": GATEWAY_NAME,
        "OPENSHELL_GATEWAY_HOST_PORT": str(GATEWAY_PORT),
    }
    env.pop("OPENSHELL_GATEWAY_ENDPOINT", None)
    _remove_docker_state()
    with pytest.MonkeyPatch.context() as mp:
        for key in ("HOME", "XDG_CONFIG_HOME", "OPENSHELL_GATEWAY"):
            mp.setenv(key, env[key])
        mp.setenv("OPENSHELL_GATEWAY_HOST_PORT", str(GATEWAY_PORT))
        mp.delenv("OPENSHELL_GATEWAY_ENDPOINT", raising=False)
        try:
            yield home, env
        finally:
            subprocess.run(
                ["openshell", "gateway", "destroy", "--name", GATEWAY_NAME],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
                env=env,
            )
            _remove_docker_state()


def _wait_for_recovery(env: dict[str, str], started_before: str) -> float:
    """Wait for the container's NEXT start, then for it to serve again."""
    started = time.monotonic()
    deadline = started + GATEWAY_RECOVERY_TIMEOUT_S
    last = ""
    while time.monotonic() < deadline:
        state = _inspect(
            "{{.State.StartedAt}} {{.State.Status}} {{.State.Health.Status}}"
        )
        started_at, _, health = state.partition(" ")
        if started_at != started_before and health == "running healthy":
            listed = _sandbox_list(env)
            if listed.returncode == 0:
                return time.monotonic() - started
            last = f"{state}; sandbox list exited {listed.returncode}: {listed.stderr}"
        else:
            last = state
        time.sleep(3)
    pytest.fail(
        f"{CONTAINER} did not come back within {GATEWAY_RECOVERY_TIMEOUT_S}s; "
        f"last state: {last}",
        pytrace=False,
    )


class TestGatewaySurvivesProcessExit:
    def test_restarted_gateway_keeps_certs_and_port_and_is_reused(self, gateway_env):
        home, env = gateway_env

        assert sandbox_mod.ensure_host_gateway() is True
        assert json.loads(_inspect("{{json .HostConfig.RestartPolicy}}")) == {
            "Name": "unless-stopped",
            "MaximumRetryCount": 0,
        }
        container_id = _inspect("{{.Id}}")
        port_bindings = json.loads(_inspect("{{json .HostConfig.PortBindings}}"))
        assert port_bindings == {
            "30051/tcp": [{"HostIp": "0.0.0.0", "HostPort": str(GATEWAY_PORT)}]
        }
        client_certs = _client_cert_digests(home)
        served_cert = _served_cert_digest(home)
        assert _inspect("{{.RestartCount}}") == "0"
        started_before = _inspect("{{.State.StartedAt}}")

        killed = _docker("exec", CONTAINER, "kill", "-TERM", "1")
        assert killed.returncode == 0, killed.stderr
        recovery_s = _wait_for_recovery(env, started_before)

        assert _inspect("{{.Id}}") == container_id, (
            "Docker must restart the same container, not a recreated one"
        )
        assert _inspect("{{.RestartCount}}") == "1"
        assert json.loads(_inspect("{{json .HostConfig.PortBindings}}")) == (
            port_bindings
        )
        assert _client_cert_digests(home) == client_certs
        assert _served_cert_digest(home) == served_cert, (
            f"the restarted gateway presents a different certificate after "
            f"{recovery_s:.0f}s; the cluster's synced certs would no longer match"
        )

        assert sandbox_mod.ensure_host_gateway() is True
        assert _inspect("{{.Id}}") == container_id, (
            "a recovered gateway must be reused, never recreated with new certs"
        )
        assert _client_cert_digests(home) == client_certs


@pytest.fixture
def owned_container():
    """A labelled stand-in container whose restart policy the tests change."""
    name = f"cogniverse-restart-policy-{os.getpid()}"
    _docker("rm", "-f", name)
    created = _docker(
        "run",
        "-d",
        "--name",
        name,
        "--label",
        f"cogniverse-test-owner-pid={os.getpid()}",
        "busybox:1.36",
        "sleep",
        "3600",
        timeout=180,
    )
    assert created.returncode == 0, created.stderr
    try:
        yield name
    finally:
        _docker("rm", "-f", name)


class TestRestartPolicyConcurrency:
    def test_concurrent_bootstraps_converge_on_one_policy(self, owned_container):
        workers = 8
        barrier = threading.Barrier(workers)
        errors: list[BaseException] = []
        completed: list[int] = []
        lock = threading.Lock()

        def apply(index: int) -> None:
            barrier.wait()
            try:
                sandbox_mod.restart_gateway_on_boot(owned_container)
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)
                return
            with lock:
                completed.append(index)

        threads = [threading.Thread(target=apply, args=(i,)) for i in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)

        assert errors == []
        assert sorted(completed) == list(range(workers))
        policy = _docker(
            "inspect", "--format", "{{json .HostConfig.RestartPolicy}}", owned_container
        )
        assert json.loads(policy.stdout) == {
            "Name": "unless-stopped",
            "MaximumRetryCount": 0,
        }


class TestRestartPolicyFaults:
    def test_missing_container_raises_with_its_name(self):
        name = f"openshell-cluster-absent-{os.getpid()}"
        with pytest.raises(RuntimeError) as raised:
            sandbox_mod.restart_gateway_on_boot(name)
        message = str(raised.value)
        assert message.startswith(
            f"could not set restart policy unless-stopped on {name}: "
        )
        assert f"No such container: {name}" in message

    def test_unreachable_docker_daemon_raises_and_leaves_policy(
        self, owned_container, tmp_path, monkeypatch
    ):
        dead_socket = tmp_path / "docker.sock"
        monkeypatch.setenv("DOCKER_HOST", f"unix://{dead_socket}")
        with pytest.raises(RuntimeError) as raised:
            sandbox_mod.restart_gateway_on_boot(owned_container)
        assert str(raised.value).startswith(
            f"could not set restart policy unless-stopped on {owned_container}: "
        )
        assert str(dead_socket) in str(raised.value)
        monkeypatch.delenv("DOCKER_HOST")
        policy = _docker(
            "inspect", "--format", "{{json .HostConfig.RestartPolicy}}", owned_container
        )
        assert json.loads(policy.stdout) == {"Name": "no", "MaximumRetryCount": 0}
