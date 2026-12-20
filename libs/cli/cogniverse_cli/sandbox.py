"""OpenShell sandbox gateway setup for the coding agent.

Handles three concerns:

1. Ensuring the ``openshell`` host CLI is installed and the gateway is running.
2. Syncing the gateway's mTLS certs and metadata into k8s secrets/configmaps
   so the runtime pod can reach the host gateway via host.docker.internal.
3. Re-syncing certs on demand (after rotation) without rebuilding anything.

The runtime pod picks up the certs via volume mounts defined in the Helm
chart (``runtime.sandbox.enabled`` = true).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import ssl
import subprocess
import time
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()

from cogniverse_cli.constants import NAMESPACE  # noqa: F401

MTLS_SECRET = "openshell-mtls"
METADATA_CONFIGMAP = "openshell-metadata"
ACTIVE_CONFIGMAP = "openshell-active"
GATEWAY_NAME = "cogniverse"


def pod_gateway_endpoint(metadata: dict) -> str:
    """Return the gateway endpoint as seen from inside the runtime pod.

    ``metadata`` is the active gateway's own ``metadata.json``; its
    ``gateway_port`` is the host port the gateway listens on, so the
    pod-facing endpoint can never drift from the real port. The runtime
    pod maps ``host.docker.internal`` to the host via ``hostAliases``.
    """
    port = metadata.get("gateway_port")
    if not isinstance(port, int) or port <= 0:
        raise ValueError(
            "active gateway metadata has no positive integer gateway_port: "
            f"{metadata!r}"
        )
    return f"https://host.docker.internal:{port}"


def active_gateway_metadata() -> dict:
    """Load the active gateway's ``metadata.json``; raise when none is active."""
    gateway_dir = get_active_gateway_dir()
    if gateway_dir is None:
        raise RuntimeError(
            "no active OpenShell gateway: ~/.config/openshell/active_gateway is "
            "missing or names a gateway directory that does not exist"
        )
    metadata_file = gateway_dir / "metadata.json"
    if not metadata_file.exists():
        raise RuntimeError(f"active gateway metadata missing: {metadata_file}")
    return json.loads(metadata_file.read_text())


# Version pin — must match the openshell Python package version pinned in
# libs/runtime/pyproject.toml so the runtime SDK and host gateway speak the
# same gRPC/mTLS protocol.
OPENSHELL_VERSION = "v0.0.13"
OPENSHELL_INSTALL_URL = (
    "https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh"
)


def openshell_installed() -> bool:
    """Return True if the openshell CLI is available on the host."""
    if shutil.which("openshell") is not None:
        return True
    # Also check the default install location (~/.local/bin/openshell)
    fallback = Path.home() / ".local" / "bin" / "openshell"
    return fallback.exists()


def install_openshell() -> bool:
    """Download and install the openshell CLI to ~/.local/bin.

    Uses NVIDIA's install script with version pinned to OPENSHELL_VERSION.
    Returns True on success.
    """
    console.print(f"Installing openshell {OPENSHELL_VERSION}...")
    try:
        result = subprocess.run(
            [
                "sh",
                "-c",
                f"curl -LsSf {OPENSHELL_INSTALL_URL} | OPENSHELL_VERSION={OPENSHELL_VERSION} sh",
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        console.print("[red]openshell install timed out[/red]")
        return False

    if result.returncode != 0:
        console.print(f"[red]openshell install failed: {result.stderr[:300]}[/red]")
        return False

    if not openshell_installed():
        console.print(
            "[red]openshell install completed but CLI not found on PATH[/red]"
        )
        console.print("  [dim]Check ~/.local/bin is in PATH[/dim]")
        return False

    return True


def get_active_gateway_dir() -> Optional[Path]:
    """Return the config directory of the active openshell gateway, or None."""
    config_root = Path.home() / ".config" / "openshell"
    active_file = config_root / "active_gateway"
    if not active_file.exists():
        return None
    name = active_file.read_text().strip()
    if not name:
        return None
    gateway_dir = config_root / "gateways" / name
    if not gateway_dir.exists():
        return None
    return gateway_dir


def gateway_running() -> bool:
    """Return True if a registered openshell gateway is accepting connections.

    Registration is not liveness: ``metadata.json`` and the
    ``active_gateway`` pointer outlive the process they describe, so a
    gateway that died still reports an endpoint. Callers use this to decide
    whether to start one, so the advertised port is dialled here.
    """
    return gateway_registered() and gateway_port_accepting_connections()


def gateway_registered() -> bool:
    """Return True if a gateway registration exists, live or not.

    ``gateway info`` reads ``metadata.json`` and the ``active_gateway``
    pointer, both of which outlive the process. Callers pair this with
    ``gateway_port_accepting_connections`` to tell a live gateway from a
    stale record.
    """
    if not openshell_installed():
        return False
    try:
        result = subprocess.run(
            ["openshell", "gateway", "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return result.returncode == 0 and "Gateway endpoint" in result.stdout


def gateway_port_accepting_connections(timeout_s: float = 2.0) -> bool:
    """Return True if the active gateway's advertised port accepts a TCP connect."""
    try:
        port = active_gateway_metadata().get("gateway_port")
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError):
        return False
    if not isinstance(port, int) or port <= 0:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout_s)
        return probe.connect_ex(("127.0.0.1", port)) == 0


# The gateway container healthcheck's own give-up bound: a 20 s start period
# plus 60 retries 5 s apart.
GATEWAY_SERVE_TIMEOUT_S = 320


def gateway_completes_mtls_handshake(timeout_s: float = 5.0) -> bool:
    """Return True if the active gateway completes a TLS handshake on its
    advertised port, verified against its CA and presenting its client
    certificate.

    A TCP accept is not enough: Docker's port mapping accepts on the host
    port while the gateway pod inside the container is not yet serving, and
    the TLS handshake then ends in EOF.
    """
    gateway_dir = get_active_gateway_dir()
    if gateway_dir is None:
        return False
    try:
        port = active_gateway_metadata().get("gateway_port")
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError):
        return False
    if not isinstance(port, int) or port <= 0:
        return False
    mtls = gateway_dir / "mtls"
    try:
        context = ssl.create_default_context(cafile=str(mtls / "ca.crt"))
        context.load_cert_chain(str(mtls / "tls.crt"), str(mtls / "tls.key"))
    except OSError:
        return False
    context.set_alpn_protocols(["h2"])
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s) as raw:
            with context.wrap_socket(raw, server_hostname="127.0.0.1"):
                return True
    except OSError:
        return False


def wait_for_gateway_handshake(deadline_s: float, poll_s: float = 2.0) -> bool:
    """Return True once the active gateway completes an mTLS handshake;
    False if it has not within ``deadline_s``."""
    deadline = time.monotonic() + deadline_s
    while True:
        if gateway_completes_mtls_handshake():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)


def start_gateway() -> bool:
    """Start the openshell gateway. Returns True on success.

    Uses ``--port 28080`` because k3d's serverlb container holds host
    port 8080 (the OpenShell default) in any session where ``cogniverse
    up`` has been run, which makes the bare ``openshell gateway start``
    fail with a port-in-use error. 28080 is in the same range as the
    other cogniverse-bound host ports (28000-28400) and free under k3d.
    Honors ``OPENSHELL_GATEWAY_HOST_PORT`` for environments that need a
    different mapping.
    """
    if not openshell_installed():
        console.print(
            "[yellow]openshell CLI not found. Install with: "
            "`curl -LsSf https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh | sh`"
            "[/yellow]"
        )
        return False

    host_port = os.environ.get("OPENSHELL_GATEWAY_HOST_PORT", "28080")
    argv = ["openshell", "gateway", "start", "--port", str(host_port)]
    if gateway_registered() and not gateway_port_accepting_connections():
        # The registration survived the process it describes. Without
        # --recreate the CLI reuses it silently when non-interactive, so the
        # port stays closed and every later start is a no-op.
        argv.append("--recreate")
        console.print(
            f"Recreating OpenShell gateway on port {host_port} "
            "(registered but not accepting connections)..."
        )
    else:
        console.print(f"Starting OpenShell gateway on port {host_port}...")
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=GATEWAY_SERVE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        console.print(
            f"[red]Gateway start timed out after {GATEWAY_SERVE_TIMEOUT_S}s[/red]"
        )
        return False

    if result.returncode != 0:
        console.print(f"[red]Gateway start failed: {result.stderr[:300]}[/red]")
        return False

    return gateway_running()


def _kubectl(
    args: list[str],
    *,
    input_data: Optional[str] = None,
    kube_context: Optional[str] = None,
) -> subprocess.CompletedProcess:
    command = ["kubectl"]
    if kube_context:
        command += ["--context", kube_context]
    command += args
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        input=input_data,
    )


def sync_gateway_certs_to_cluster(*, kube_context: Optional[str] = None) -> bool:
    """Sync openshell gateway mTLS certs + metadata into k8s resources.

    Idempotent — re-creates the secret and configmaps from the current
    gateway state each time. Call this:
    - During ``cogniverse up`` after the cluster is ready.
    - After the gateway is restarted (cert rotation).
    - Before running coding agent e2e tests.

    Returns True on success.
    """
    gateway_dir = get_active_gateway_dir()
    if gateway_dir is None:
        console.print("[red]No active openshell gateway found[/red]")
        return False

    metadata_file = gateway_dir / "metadata.json"
    if not metadata_file.exists():
        console.print(f"[red]Gateway metadata missing: {metadata_file}[/red]")
        return False

    mtls_dir = gateway_dir / "mtls"
    ca_crt = mtls_dir / "ca.crt"
    tls_crt = mtls_dir / "tls.crt"
    tls_key = mtls_dir / "tls.key"
    for cert in (ca_crt, tls_crt, tls_key):
        if not cert.exists():
            console.print(f"[red]Gateway cert missing: {cert}[/red]")
            return False

    ns_check = _kubectl(["get", "namespace", NAMESPACE], kube_context=kube_context)
    if ns_check.returncode != 0:
        _kubectl(["create", "namespace", NAMESPACE], kube_context=kube_context)

    secret_yaml = _kubectl(
        [
            "create",
            "secret",
            "generic",
            MTLS_SECRET,
            "-n",
            NAMESPACE,
            f"--from-file=ca.crt={ca_crt}",
            f"--from-file=tls.crt={tls_crt}",
            f"--from-file=tls.key={tls_key}",
            "--dry-run=client",
            "-o",
            "yaml",
        ],
        kube_context=kube_context,
    )
    if secret_yaml.returncode != 0:
        console.print(f"[red]Failed to build mTLS secret: {secret_yaml.stderr}[/red]")
        return False
    apply_secret = _kubectl(
        ["apply", "-f", "-"], input_data=secret_yaml.stdout, kube_context=kube_context
    )
    if apply_secret.returncode != 0:
        console.print(f"[red]Failed to apply mTLS secret: {apply_secret.stderr}[/red]")
        return False

    metadata = json.loads(metadata_file.read_text())
    metadata["gateway_endpoint"] = pod_gateway_endpoint(metadata)
    metadata_for_pod = json.dumps(metadata)

    proc = _kubectl(
        [
            "create",
            "configmap",
            METADATA_CONFIGMAP,
            "-n",
            NAMESPACE,
            f"--from-literal=metadata.json={metadata_for_pod}",
            "--dry-run=client",
            "-o",
            "yaml",
        ],
        kube_context=kube_context,
    )
    if proc.returncode != 0:
        console.print(f"[red]Failed to build metadata configmap: {proc.stderr}[/red]")
        return False
    apply_meta = _kubectl(
        ["apply", "-f", "-"], input_data=proc.stdout, kube_context=kube_context
    )
    if apply_meta.returncode != 0:
        console.print(
            f"[red]Failed to apply metadata configmap: {apply_meta.stderr}[/red]"
        )
        return False

    active_yaml = _kubectl(
        [
            "create",
            "configmap",
            ACTIVE_CONFIGMAP,
            "-n",
            NAMESPACE,
            f"--from-literal=active_gateway={GATEWAY_NAME}",
            "--dry-run=client",
            "-o",
            "yaml",
        ],
        kube_context=kube_context,
    )
    apply_active = _kubectl(
        ["apply", "-f", "-"],
        input_data=active_yaml.stdout,
        kube_context=kube_context,
    )
    if apply_active.returncode != 0:
        console.print(
            f"[red]Failed to apply active configmap: {apply_active.stderr}[/red]"
        )
        return False

    console.print(
        f"[green]OpenShell gateway certs synced to {NAMESPACE} namespace[/green]"
    )
    return True


GATEWAY_RESTART_POLICY = "unless-stopped"


def gateway_container(gateway_name: str) -> str:
    """The Docker container ``openshell gateway start`` runs ``gateway_name`` in."""
    return f"openshell-cluster-{gateway_name}"


def restart_gateway_on_boot(container: str) -> None:
    """Give the gateway container a restart policy so Docker starts it again
    after a host reboot or a crash of its process.

    ``openshell gateway start`` creates the container with no restart
    policy. A restarted container keeps its K3s volume, its mTLS certs and
    its port mapping, so the certs already synced into the cluster stay
    valid and nothing has to be re-synced. ``unless-stopped`` keeps a
    gateway someone stopped on purpose stopped.

    Raises:
        RuntimeError: Docker did not apply the policy; names the container
            and Docker's error.
    """
    try:
        result = subprocess.run(
            ["docker", "update", "--restart", GATEWAY_RESTART_POLICY, container],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        raise RuntimeError(
            f"could not set restart policy {GATEWAY_RESTART_POLICY} on "
            f"{container}: {exc}"
        ) from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"could not set restart policy {GATEWAY_RESTART_POLICY} on "
            f"{container}: {result.stderr.strip()}"
        )


def ensure_host_gateway() -> bool:
    """Install the openshell CLI if missing, start the host gateway if it is
    not running, and make Docker restart it after a reboot. Returns True
    once the gateway completes an mTLS handshake on the host; False if it
    has not within ``GATEWAY_SERVE_TIMEOUT_S``.

    Raises:
        RuntimeError: The restart policy could not be applied.
    """
    if not openshell_installed():
        if not install_openshell():
            return False

    if not gateway_running():
        # An unclean shutdown corrupts the gateway's internal cluster state.
        # The recreate removes the corrupt registration and then fails on it;
        # the retry builds clean because the first attempt cleared it.
        if not start_gateway() and not start_gateway():
            return False
    metadata = active_gateway_metadata()
    restart_gateway_on_boot(gateway_container(metadata["name"]))
    if not wait_for_gateway_handshake(GATEWAY_SERVE_TIMEOUT_S):
        console.print(
            f"[red]OpenShell gateway {metadata['name']} did not complete an "
            f"mTLS handshake on port {metadata.get('gateway_port')} within "
            f"{GATEWAY_SERVE_TIMEOUT_S}s[/red]"
        )
        return False
    return True


def ensure_sandbox_ready(*, kube_context: Optional[str] = None) -> bool:
    """End-to-end setup: install CLI if missing → start gateway → sync certs.

    The openshell Python SDK is baked into the runtime image. This function
    sets up the *host-side* gateway that the runtime pod connects to, doing
    everything needed: auto-installs the CLI, starts the gateway daemon,
    and syncs mTLS certs into the cluster.

    Returns True if the sandbox is ready.
    """
    if not ensure_host_gateway():
        return False
    return sync_gateway_certs_to_cluster(kube_context=kube_context)
