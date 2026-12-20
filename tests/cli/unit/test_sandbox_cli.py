"""Unit tests for the sandbox CLI subgroup and cogniverse_cli.sandbox helpers."""

from __future__ import annotations

import datetime
import ipaddress
import json
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from cogniverse_cli import sandbox as sandbox_mod
from cogniverse_cli.main import cli
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _activate_gateway(home: Path, name: str, port: int) -> None:
    gateway_dir = home / ".config" / "openshell" / "gateways" / name
    gateway_dir.mkdir(parents=True)
    (gateway_dir / "metadata.json").write_text(
        json.dumps({"name": name, "gateway_port": port}), encoding="utf-8"
    )
    (home / ".config" / "openshell" / "active_gateway").write_text(
        name, encoding="utf-8"
    )


CLIENT_CN = "gateway-client"


class _Authority:
    """A CA that issues the gateway's server certificate and its client
    certificate, as ``openshell gateway start`` does."""

    def __init__(self, cn: str):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
        now = datetime.datetime.now(datetime.timezone.utc)
        self.cert = (
            x509.CertificateBuilder()
            .subject_name(self.name)
            .issuer_name(self.name)
            .public_key(self.key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                True,
            )
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(self.key.public_key()), False
            )
            .sign(self.key, hashes.SHA256())
        )

    def issue(self, cn: str, usage) -> tuple[bytes, bytes]:
        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]))
            .issuer_name(self.name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(x509.ExtendedKeyUsage([usage]), False)
            .add_extension(
                x509.SubjectAlternativeName(
                    [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
                ),
                False,
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(
                    self.key.public_key()
                ),
                False,
            )
            .sign(self.key, hashes.SHA256())
        )
        return (
            cert.public_bytes(serialization.Encoding.PEM),
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )

    def pem(self) -> bytes:
        return self.cert.public_bytes(serialization.Encoding.PEM)


class _MtlsGateway:
    """A TLS server on the gateway's advertised port that requires a client
    certificate from the gateway's CA, recording the client CN of every
    completed handshake."""

    def __init__(self, home: Path, name: str, *, server_ca: _Authority | None = None):
        self.port = _free_port()
        _activate_gateway(home, name, self.port)
        authority = _Authority("openshell-ca")
        mtls = home / ".config" / "openshell" / "gateways" / name / "mtls"
        mtls.mkdir()
        (mtls / "ca.crt").write_bytes(authority.pem())
        client_crt, client_key = authority.issue(
            CLIENT_CN, ExtendedKeyUsageOID.CLIENT_AUTH
        )
        (mtls / "tls.crt").write_bytes(client_crt)
        (mtls / "tls.key").write_bytes(client_key)
        signer = server_ca or authority
        server_crt, server_key = signer.issue(
            "openshell-gateway", ExtendedKeyUsageOID.SERVER_AUTH
        )
        server_dir = home / f"server-{name}"
        server_dir.mkdir()
        (server_dir / "server.crt").write_bytes(server_crt)
        (server_dir / "server.key").write_bytes(server_key)
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(
            str(server_dir / "server.crt"), str(server_dir / "server.key")
        )
        self.context.load_verify_locations(str(mtls / "ca.crt"))
        self.context.verify_mode = ssl.CERT_REQUIRED
        self.context.set_alpn_protocols(["h2"])
        self.handshakes: list[str] = []
        self._lock = threading.Lock()
        self._listener: socket.socket | None = None

    def start(self) -> None:
        self._listener = socket.create_server(("127.0.0.1", self.port))
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                raw, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(raw,), daemon=True).start()

    def _serve(self, raw: socket.socket) -> None:
        raw.settimeout(5)
        try:
            with self.context.wrap_socket(raw, server_side=True) as tls:
                subject = dict(item[0] for item in tls.getpeercert()["subject"])
                with self._lock:
                    self.handshakes.append(subject["commonName"])
        except OSError:
            raw.close()

    def recorded(self, count: int) -> list[str]:
        """The recorded client CNs once ``count`` handshakes have completed
        on the server side, or after 5 s."""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.handshakes) >= count:
                    break
            time.sleep(0.02)
        with self._lock:
            return list(self.handshakes)

    def close(self) -> None:
        if self._listener is not None:
            self._listener.close()


class _AcceptAndClose:
    """Accepts and closes every connection on a port, as Docker's port
    mapping does while nothing inside the container serves it."""

    def __init__(self, port: int):
        self.listener = socket.create_server(("127.0.0.1", port))
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            conn.close()

    def __enter__(self) -> "_AcceptAndClose":
        return self

    def __exit__(self, *exc) -> None:
        self.listener.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture
def gateway_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Builds the active gateway in a private ``HOME``: its CA, client
    certificate and metadata on disk, and an mTLS server for its port that
    the test starts when the gateway should be serving."""
    monkeypatch.setenv("HOME", str(tmp_path))
    built: list[_MtlsGateway] = []

    def build(name: str, **kwargs) -> _MtlsGateway:
        gateway = _MtlsGateway(tmp_path, name, **kwargs)
        built.append(gateway)
        return gateway

    yield build
    for gateway in built:
        gateway.close()


@pytest.fixture
def serving_gateway(gateway_factory):
    """The active gateway ``openshell``, serving mTLS."""
    gateway = gateway_factory("openshell")
    gateway.start()
    return gateway


@pytest.fixture
def restart_policy_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Containers ``ensure_host_gateway`` gives a restart policy, recorded
    instead of applied: Docker itself is driven by the integration test."""
    calls: list[str] = []
    monkeypatch.setattr(sandbox_mod, "restart_gateway_on_boot", calls.append)
    return calls


class TestSandboxStatusCommand:
    """Tests for ``cogniverse sandbox status``."""

    @patch("cogniverse_cli.sandbox.openshell_installed", return_value=False)
    def test_status_not_installed(self, mock_installed: MagicMock) -> None:
        """Without the openshell CLI, prints the not-installed message only."""
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "status"])
        assert result.exit_code == 0
        assert result.output.splitlines() == ["openshell CLI not installed"]

    @patch("cogniverse_cli.sandbox.get_active_gateway_dir", return_value=None)
    @patch("cogniverse_cli.sandbox.openshell_installed", return_value=True)
    def test_status_no_active_gateway(
        self, mock_installed: MagicMock, mock_dir: MagicMock
    ) -> None:
        """Installed but no active gateway prints the no-gateway line only."""
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "status"])
        assert result.exit_code == 0
        assert result.output.splitlines() == ["No active openshell gateway"]

    @patch("cogniverse_cli.main.subprocess.run")
    @patch("cogniverse_cli.sandbox.gateway_running", return_value=True)
    @patch(
        "cogniverse_cli.sandbox.get_active_gateway_dir",
        return_value=Path("/cfg/gateways/cogniverse"),
    )
    @patch("cogniverse_cli.sandbox.openshell_installed", return_value=True)
    def test_status_running_and_synced(
        self,
        mock_installed: MagicMock,
        mock_dir: MagicMock,
        mock_running: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        """Healthy gateway with the mTLS secret present renders all four lines."""
        mock_run.return_value = _completed(returncode=0)
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "status"])
        assert result.exit_code == 0
        assert result.output.splitlines() == [
            "Active gateway: cogniverse",
            "  Config: /cfg/gateways/cogniverse",
            "  Running: yes",
            "  Synced to cluster: yes",
        ]
        kubectl_cmd = mock_run.call_args[0][0]
        assert kubectl_cmd == [
            "kubectl",
            "get",
            "secret",
            "openshell-mtls",
            "-n",
            "cogniverse",
        ]

    @patch("cogniverse_cli.main.subprocess.run")
    @patch("cogniverse_cli.sandbox.gateway_running", return_value=False)
    @patch(
        "cogniverse_cli.sandbox.get_active_gateway_dir",
        return_value=Path("/cfg/gateways/cogniverse"),
    )
    @patch("cogniverse_cli.sandbox.openshell_installed", return_value=True)
    def test_status_stopped_and_unsynced(
        self,
        mock_installed: MagicMock,
        mock_dir: MagicMock,
        mock_running: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        """Stopped gateway with a genuinely-absent secret renders no/no.

        kubectl reports a NotFound on stderr for an un-synced secret; that
        specific message is what maps to "no"."""
        mock_run.return_value = _completed(
            returncode=1,
            stderr='Error from server (NotFound): secrets "openshell-mtls" not found',
        )
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "status"])
        assert result.exit_code == 0
        assert result.output.splitlines() == [
            "Active gateway: cogniverse",
            "  Config: /cfg/gateways/cogniverse",
            "  Running: no",
            "  Synced to cluster: no",
        ]

    @patch("cogniverse_cli.main.subprocess.run")
    @patch("cogniverse_cli.sandbox.gateway_running", return_value=True)
    @patch(
        "cogniverse_cli.sandbox.get_active_gateway_dir",
        return_value=Path("/cfg/gateways/cogniverse"),
    )
    @patch("cogniverse_cli.sandbox.openshell_installed", return_value=True)
    def test_status_transient_kubectl_error_reads_unknown(
        self,
        mock_installed: MagicMock,
        mock_dir: MagicMock,
        mock_running: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        """A cluster-unreachable error is distinguished from genuine absence:
        it renders "unknown (<reason>)", not "no", so an operator can tell an
        outage from an un-synced secret."""
        mock_run.return_value = _completed(
            returncode=1,
            stderr="Unable to connect to the server",
        )
        result = CliRunner().invoke(cli, ["sandbox", "status"])
        assert result.exit_code == 0
        assert result.output.splitlines()[-1] == (
            "  Synced to cluster: unknown (Unable to connect to the server)"
        )


class TestSandboxSyncCommand:
    """Tests for ``cogniverse sandbox sync``."""

    @patch("cogniverse_cli.sandbox.sync_gateway_certs_to_cluster", return_value=True)
    def test_sync_success(self, mock_sync: MagicMock) -> None:
        """Successful sync calls the helper once and prints the restart hint."""
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "sync"])
        assert result.exit_code == 0
        mock_sync.assert_called_once_with()
        assert (
            "Sandbox certs synced. Restart runtime to pick up changes." in result.output
        )

    @patch("cogniverse_cli.sandbox.sync_gateway_certs_to_cluster", return_value=False)
    def test_sync_failure(self, mock_sync: MagicMock) -> None:
        """Failed sync exits nonzero with the click error text."""
        runner = CliRunner()
        result = runner.invoke(cli, ["sandbox", "sync"])
        assert result.exit_code == 1
        mock_sync.assert_called_once_with()
        assert "Error: Failed to sync openshell certs" in result.output


class TestOpenshellInstalled:
    """Tests for :func:`cogniverse_cli.sandbox.openshell_installed`."""

    def test_found_on_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sandbox_mod.shutil, "which", lambda name: "/usr/bin/openshell"
        )
        assert sandbox_mod.openshell_installed() is True

    def test_missing_everywhere(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(sandbox_mod.shutil, "which", lambda name: None)
        monkeypatch.setenv("HOME", str(tmp_path))
        assert sandbox_mod.openshell_installed() is False

    def test_fallback_install_location(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(sandbox_mod.shutil, "which", lambda name: None)
        monkeypatch.setenv("HOME", str(tmp_path))
        fallback = tmp_path / ".local" / "bin" / "openshell"
        fallback.parent.mkdir(parents=True)
        fallback.touch()
        assert sandbox_mod.openshell_installed() is True


class TestGetActiveGatewayDir:
    """Tests for :func:`cogniverse_cli.sandbox.get_active_gateway_dir`."""

    @pytest.fixture(autouse=True)
    def _home(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        monkeypatch.setenv("HOME", str(tmp_path))
        self.config_root = tmp_path / ".config" / "openshell"
        return tmp_path

    def test_no_active_file(self) -> None:
        assert sandbox_mod.get_active_gateway_dir() is None

    def test_blank_active_name(self) -> None:
        self.config_root.mkdir(parents=True)
        (self.config_root / "active_gateway").write_text("  \n")
        assert sandbox_mod.get_active_gateway_dir() is None

    def test_named_gateway_dir_missing(self) -> None:
        self.config_root.mkdir(parents=True)
        (self.config_root / "active_gateway").write_text("cogniverse\n")
        assert sandbox_mod.get_active_gateway_dir() is None

    def test_active_gateway_resolves(self) -> None:
        gateway_dir = self.config_root / "gateways" / "cogniverse"
        gateway_dir.mkdir(parents=True)
        (self.config_root / "active_gateway").write_text("cogniverse\n")
        assert sandbox_mod.get_active_gateway_dir() == gateway_dir


class TestGatewayRunning:
    """Tests for :func:`cogniverse_cli.sandbox.gateway_running`."""

    def test_not_installed_short_circuits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: False)
        run = MagicMock()
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        assert sandbox_mod.gateway_running() is False
        run.assert_not_called()

    def test_healthy_gateway(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        run = MagicMock(
            return_value=_completed(
                returncode=0,
                stdout="Gateway endpoint: https://localhost:19091\n",
            )
        )
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        # gateway_running is registration AND liveness: a record outlives the
        # process it describes, so the advertised port is dialled too.
        dial = MagicMock(return_value=True)
        monkeypatch.setattr(sandbox_mod, "gateway_port_accepting_connections", dial)
        assert sandbox_mod.gateway_running() is True
        assert run.call_args[0][0] == ["openshell", "gateway", "info"]
        dial.assert_called_once_with()

    def test_exit_zero_without_endpoint_marker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        run = MagicMock(return_value=_completed(returncode=0, stdout="no gateway\n"))
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        assert sandbox_mod.gateway_running() is False

    def test_nonzero_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        run = MagicMock(return_value=_completed(returncode=1))
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        assert sandbox_mod.gateway_running() is False

    def test_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        run = MagicMock(
            side_effect=subprocess.TimeoutExpired(cmd="openshell", timeout=10)
        )
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        assert sandbox_mod.gateway_running() is False

    def test_binary_vanished(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        run = MagicMock(side_effect=FileNotFoundError("openshell"))
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)
        assert sandbox_mod.gateway_running() is False


class TestPodGatewayEndpoint:
    """The pod-facing endpoint takes its port from the active gateway's metadata."""

    def test_port_comes_from_the_gateway_metadata(self) -> None:
        metadata = {
            "name": "cogniverse-test-gw",
            "gateway_endpoint": "https://127.0.0.1:19090",
            "is_remote": False,
            "gateway_port": 19090,
        }
        assert (
            sandbox_mod.pod_gateway_endpoint(metadata)
            == "https://host.docker.internal:19090"
        )

    @pytest.mark.parametrize(
        "metadata",
        [
            {"name": "cogniverse", "gateway_endpoint": "https://127.0.0.1:28080"},
            {"name": "cogniverse", "gateway_port": "28080"},
            {"name": "cogniverse", "gateway_port": 0},
        ],
        ids=["missing", "string", "zero"],
    )
    def test_metadata_without_a_usable_port_is_rejected(self, metadata) -> None:
        with pytest.raises(ValueError, match="no positive integer gateway_port"):
            sandbox_mod.pod_gateway_endpoint(metadata)


class TestActiveGatewayMetadata:
    def test_reads_the_active_gateway_metadata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        config_root = tmp_path / ".config" / "openshell"
        gateway_dir = config_root / "gateways" / "cogniverse-test-gw"
        gateway_dir.mkdir(parents=True)
        (config_root / "active_gateway").write_text("cogniverse-test-gw\n")
        (gateway_dir / "metadata.json").write_text(
            json.dumps({"name": "cogniverse-test-gw", "gateway_port": 19090})
        )
        assert sandbox_mod.active_gateway_metadata() == {
            "name": "cogniverse-test-gw",
            "gateway_port": 19090,
        }

    def test_no_active_gateway_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        with pytest.raises(RuntimeError, match="no active OpenShell gateway"):
            sandbox_mod.active_gateway_metadata()


class TestSyncGatewayCertsToCluster:
    """Tests for :func:`cogniverse_cli.sandbox.sync_gateway_certs_to_cluster`."""

    @pytest.fixture(autouse=True)
    def _home(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        self.config_root = tmp_path / ".config" / "openshell"

    def _build_gateway(self, *, metadata: bool = True, certs: bool = True) -> Path:
        gateway_dir = self.config_root / "gateways" / "cogniverse"
        gateway_dir.mkdir(parents=True)
        (self.config_root / "active_gateway").write_text("cogniverse\n")
        if metadata:
            (gateway_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "gateway_endpoint": "https://127.0.0.1:19090",
                        "gateway_port": 19090,
                        "token": "t",
                    }
                )
            )
        if certs:
            mtls_dir = gateway_dir / "mtls"
            mtls_dir.mkdir()
            for name in ("ca.crt", "tls.crt", "tls.key"):
                (mtls_dir / name).write_text(name)
        return gateway_dir

    def test_no_active_gateway_fails(self) -> None:
        assert sandbox_mod.sync_gateway_certs_to_cluster() is False

    def test_missing_metadata_fails(self) -> None:
        self._build_gateway(metadata=False)
        assert sandbox_mod.sync_gateway_certs_to_cluster() is False

    def test_missing_cert_fails(self) -> None:
        gateway_dir = self._build_gateway()
        (gateway_dir / "mtls" / "tls.key").unlink()
        assert sandbox_mod.sync_gateway_certs_to_cluster() is False

    def test_happy_path_applies_secret_and_configmaps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gateway_dir = self._build_gateway()
        mtls_dir = gateway_dir / "mtls"

        kubectl_calls: list[tuple[str | None, list[str], str | None]] = []
        metadata_stdout = "metadata-yaml"

        def fake_kubectl(
            args: list[str],
            *,
            input_data: str | None = None,
            kube_context: str | None = None,
        ):
            kubectl_calls.append((kube_context, args, input_data))
            if args[:3] == ["create", "configmap", "openshell-metadata"]:
                return _completed(returncode=0, stdout=metadata_stdout)
            return _completed(returncode=0, stdout="rendered-yaml")

        monkeypatch.setattr(sandbox_mod, "_kubectl", fake_kubectl)

        assert (
            sandbox_mod.sync_gateway_certs_to_cluster(kube_context="k3d-cogniverse-e2e")
            is True
        )

        assert kubectl_calls[0] == (
            "k3d-cogniverse-e2e",
            ["get", "namespace", "cogniverse"],
            None,
        )
        assert kubectl_calls[1] == (
            "k3d-cogniverse-e2e",
            [
                "create",
                "secret",
                "generic",
                "openshell-mtls",
                "-n",
                "cogniverse",
                f"--from-file=ca.crt={mtls_dir / 'ca.crt'}",
                f"--from-file=tls.crt={mtls_dir / 'tls.crt'}",
                f"--from-file=tls.key={mtls_dir / 'tls.key'}",
                "--dry-run=client",
                "-o",
                "yaml",
            ],
            None,
        )
        assert kubectl_calls[2] == (
            "k3d-cogniverse-e2e",
            ["apply", "-f", "-"],
            "rendered-yaml",
        )
        expected_pod_metadata = json.dumps(
            {
                "gateway_endpoint": "https://host.docker.internal:19090",
                "gateway_port": 19090,
                "token": "t",
            }
        )
        assert kubectl_calls[3] == (
            "k3d-cogniverse-e2e",
            [
                "create",
                "configmap",
                "openshell-metadata",
                "-n",
                "cogniverse",
                f"--from-literal=metadata.json={expected_pod_metadata}",
                "--dry-run=client",
                "-o",
                "yaml",
            ],
            None,
        )
        assert kubectl_calls[4] == (
            "k3d-cogniverse-e2e",
            ["apply", "-f", "-"],
            "metadata-yaml",
        )

        assert kubectl_calls[5] == (
            "k3d-cogniverse-e2e",
            [
                "create",
                "configmap",
                "openshell-active",
                "-n",
                "cogniverse",
                "--from-literal=active_gateway=cogniverse",
                "--dry-run=client",
                "-o",
                "yaml",
            ],
            None,
        )
        assert kubectl_calls[6] == (
            "k3d-cogniverse-e2e",
            ["apply", "-f", "-"],
            "rendered-yaml",
        )
        assert len(kubectl_calls) == 7

    def test_secret_apply_failure_stops_sync(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._build_gateway()

        def fake_kubectl(
            args: list[str],
            *,
            input_data: str | None = None,
            kube_context: str | None = None,
        ):
            if args[:1] == ["apply"]:
                return _completed(returncode=1, stderr="denied")
            return _completed(returncode=0, stdout="rendered-yaml")

        run = MagicMock()
        monkeypatch.setattr(sandbox_mod, "_kubectl", fake_kubectl)
        monkeypatch.setattr(sandbox_mod.subprocess, "run", run)

        assert sandbox_mod.sync_gateway_certs_to_cluster() is False
        run.assert_not_called()


class TestEnsureSandboxReady:
    """Tests for :func:`cogniverse_cli.sandbox.ensure_sandbox_ready`."""

    def test_threads_kube_context_into_sync(
        self,
        monkeypatch: pytest.MonkeyPatch,
        serving_gateway: _MtlsGateway,
        restart_policy_calls: list[str],
    ) -> None:
        sync_calls: list[str | None] = []
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: True)
        monkeypatch.setattr(
            sandbox_mod,
            "sync_gateway_certs_to_cluster",
            lambda *, kube_context=None: sync_calls.append(kube_context) or True,
        )

        assert (
            sandbox_mod.ensure_sandbox_ready(kube_context="k3d-cogniverse-e2e") is True
        )
        assert sync_calls == ["k3d-cogniverse-e2e"]
        assert restart_policy_calls == ["openshell-cluster-openshell"]
        assert serving_gateway.recorded(1) == [CLIENT_CN]


class TestGatewayRunningRequiresAReachablePort:
    """Registration outlives the process, so readiness must dial the port."""

    @staticmethod
    def _write_active_gateway(home: Path, port: int) -> None:
        _activate_gateway(home, "gw", port)

    @staticmethod
    def _closed_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    def test_dead_port_is_not_accepting(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        self._write_active_gateway(tmp_path, self._closed_port())
        assert sandbox_mod.gateway_port_accepting_connections(timeout_s=1.0) is False

    def test_live_listener_is_accepting(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            self._write_active_gateway(tmp_path, int(listener.getsockname()[1]))
            assert sandbox_mod.gateway_port_accepting_connections(timeout_s=1.0) is True

    def test_registered_but_dead_gateway_is_not_running(self, tmp_path, monkeypatch):
        """The reported bug: `gateway info` succeeds for a gateway with no listener."""
        monkeypatch.setenv("HOME", str(tmp_path))
        self._write_active_gateway(tmp_path, self._closed_port())
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(
            sandbox_mod.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(
                a[0] if a else [], 0, "Gateway endpoint: https://127.0.0.1:1\n", ""
            ),
        )
        assert sandbox_mod.gateway_running() is False

    def test_dead_gateway_is_restarted_rather_than_reused(
        self, gateway_factory, monkeypatch, restart_policy_calls
    ):
        gateway = gateway_factory("gw")
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(
            sandbox_mod.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(
                a[0] if a else [], 0, "Gateway endpoint: https://127.0.0.1:1\n", ""
            ),
        )
        started: list[bool] = []

        def start() -> bool:
            started.append(True)
            gateway.start()
            return True

        monkeypatch.setattr(sandbox_mod, "start_gateway", start)
        assert sandbox_mod.ensure_host_gateway() is True
        assert started == [True]
        assert restart_policy_calls == ["openshell-cluster-gw"]
        assert gateway.recorded(1) == [CLIENT_CN]

    def test_live_gateway_is_reused_without_start(
        self, monkeypatch, serving_gateway, restart_policy_calls
    ):
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: True)
        start = MagicMock(side_effect=AssertionError("start_gateway must not run"))
        monkeypatch.setattr(sandbox_mod, "start_gateway", start)

        assert sandbox_mod.ensure_host_gateway() is True
        start.assert_not_called()
        assert restart_policy_calls == ["openshell-cluster-openshell"], (
            "a gateway created before its restart policy existed gets one on reuse"
        )
        assert serving_gateway.recorded(1) == [CLIENT_CN]


class TestStartGatewayRecoversStaleRegistration:
    """A registered-but-dead gateway must be recreated, not reused.

    ``openshell gateway start`` reuses an existing registration silently in
    non-interactive mode, and the registration outlives the process it
    describes. Reusing one whose port is closed leaves the port closed for
    good, so a host reboot or an OOM kill wedges every caller permanently.
    """

    def _run_start(self, monkeypatch, *, registered: bool, port_open: bool):
        calls: list[list[str]] = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            return _completed(returncode=0)

        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
        monkeypatch.setattr(
            sandbox_mod, "gateway_registered", lambda: registered, raising=False
        )
        monkeypatch.setattr(
            sandbox_mod, "gateway_port_accepting_connections", lambda: port_open
        )
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: port_open)
        result = sandbox_mod.start_gateway()
        return result, calls

    def test_stale_registration_forces_recreate(self, monkeypatch):
        _, calls = self._run_start(monkeypatch, registered=True, port_open=False)

        assert calls == [
            ["openshell", "gateway", "start", "--port", "28080", "--recreate"]
        ], (
            "a registered gateway whose port is closed must be recreated; "
            f"argv was {calls}"
        )

    def test_unregistered_gateway_starts_without_recreate(self, monkeypatch):
        _, calls = self._run_start(monkeypatch, registered=False, port_open=True)

        assert calls == [["openshell", "gateway", "start", "--port", "28080"]], (
            f"a first start must not destroy anything; argv was {calls}"
        )

    def test_a_start_gets_the_container_healthcheck_limit(self, monkeypatch, capsys):
        """A fresh gateway boots K3s and pulls its pod image inside the
        container; the start is given as long as the container's own
        healthcheck allows before it is reported timed out."""
        timeouts: list[float] = []

        def slow_run(argv, **kwargs):
            timeouts.append(kwargs["timeout"])
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_registered", lambda: False)
        monkeypatch.setattr(sandbox_mod.subprocess, "run", slow_run)

        assert sandbox_mod.start_gateway() is False
        assert timeouts == [320]
        assert capsys.readouterr().out.splitlines() == [
            "Starting OpenShell gateway on port 28080...",
            "Gateway start timed out after 320s",
        ]


class TestEnsureHostGatewayRecoversCorruptedState:
    """An unclean shutdown corrupts the gateway's internal cluster state.

    The recreate path removes the corrupt registration and then fails on it,
    reporting "Corrupted cluster state"; a second attempt builds clean
    because the first one cleared it. A single attempt therefore leaves
    every caller wedged after a power cycle, which is exactly when the
    corruption happens.
    """

    def test_retries_once_after_a_failed_start(
        self, monkeypatch, serving_gateway, restart_policy_calls
    ):
        attempts: list[int] = []

        def fake_start() -> bool:
            attempts.append(len(attempts) + 1)
            return len(attempts) > 1

        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: False)
        monkeypatch.setattr(sandbox_mod, "start_gateway", fake_start)

        assert sandbox_mod.ensure_host_gateway() is True
        assert attempts == [1, 2], (
            "a failed start clears the corrupt state, so the retry is what "
            f"recovers it; attempts were {attempts}"
        )
        assert restart_policy_calls == ["openshell-cluster-openshell"]

    def test_gives_up_after_the_retry(self, monkeypatch, restart_policy_calls):
        attempts: list[int] = []

        def fake_start() -> bool:
            attempts.append(len(attempts) + 1)
            return False

        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: False)
        monkeypatch.setattr(sandbox_mod, "start_gateway", fake_start)

        assert sandbox_mod.ensure_host_gateway() is False
        assert attempts == [1, 2], (
            f"two failures is a real failure, not a loop; attempts were {attempts}"
        )
        assert restart_policy_calls == []


class TestGatewayReadinessIsAnMtlsHandshake:
    """A TCP accept is not readiness: Docker's port mapping accepts on the
    gateway's host port while the gateway pod inside the container is not
    serving, and the handshake then ends in EOF."""

    def test_a_serving_gateway_completes_the_handshake_with_its_client_cert(
        self, serving_gateway
    ):
        assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=5.0) is True
        assert serving_gateway.recorded(1) == [CLIENT_CN]

    def test_a_port_that_accepts_then_closes_is_not_serving(self, gateway_factory):
        gateway = gateway_factory("openshell")
        with _AcceptAndClose(gateway.port):
            assert sandbox_mod.gateway_port_accepting_connections(timeout_s=1.0) is True
            assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=1.0) is False

    def test_a_closed_port_is_not_serving(self, gateway_factory):
        gateway_factory("openshell")
        assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=1.0) is False

    def test_a_gateway_certificate_from_another_ca_is_not_trusted(
        self, gateway_factory
    ):
        gateway = gateway_factory("openshell", server_ca=_Authority("other-ca"))
        gateway.start()
        assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=5.0) is False
        assert gateway.handshakes == []

    def test_a_missing_client_key_is_not_serving(self, serving_gateway, tmp_path):
        (
            tmp_path / ".config" / "openshell" / "gateways" / "openshell" / "mtls"
        ).joinpath("tls.key").unlink()
        assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=5.0) is False
        assert serving_gateway.handshakes == []

    def test_a_hung_gateway_fails_within_the_probe_timeout(self, gateway_factory):
        gateway = gateway_factory("openshell")
        # Listening without accepting: the kernel completes the TCP connect
        # and nothing ever answers the TLS hello.
        with socket.create_server(("127.0.0.1", gateway.port)):
            started = time.monotonic()
            assert sandbox_mod.gateway_completes_mtls_handshake(timeout_s=0.5) is False
            elapsed = time.monotonic() - started
        assert 0.5 <= elapsed < 2.0, elapsed

    def test_the_wait_returns_once_the_gateway_starts_serving(self, gateway_factory):
        gateway = gateway_factory("openshell")
        timer = threading.Timer(1.0, gateway.start)
        timer.start()
        started = time.monotonic()
        try:
            assert sandbox_mod.wait_for_gateway_handshake(10.0, poll_s=0.2) is True
            elapsed = time.monotonic() - started
        finally:
            timer.cancel()
        assert 1.0 <= elapsed < 3.0, elapsed
        assert gateway.recorded(1) == [CLIENT_CN]

    def test_the_wait_gives_up_at_its_deadline(self, gateway_factory):
        gateway = gateway_factory("openshell")
        with _AcceptAndClose(gateway.port):
            started = time.monotonic()
            assert sandbox_mod.wait_for_gateway_handshake(1.0, poll_s=0.2) is False
            elapsed = time.monotonic() - started
        assert 1.0 <= elapsed < 2.0, elapsed

    def test_ensure_reports_a_gateway_that_accepts_but_never_handshakes(
        self, gateway_factory, monkeypatch, restart_policy_calls, capsys
    ):
        gateway = gateway_factory("openshell")
        monkeypatch.setattr(sandbox_mod, "openshell_installed", lambda: True)
        monkeypatch.setattr(sandbox_mod, "gateway_running", lambda: True)
        start = MagicMock(side_effect=AssertionError("start_gateway must not run"))
        monkeypatch.setattr(sandbox_mod, "start_gateway", start)
        monkeypatch.setattr(sandbox_mod, "GATEWAY_SERVE_TIMEOUT_S", 1)

        with _AcceptAndClose(gateway.port):
            assert sandbox_mod.ensure_host_gateway() is False

        start.assert_not_called()
        assert restart_policy_calls == ["openshell-cluster-openshell"]
        assert " ".join(capsys.readouterr().out.split()) == (
            "OpenShell gateway openshell did not complete an mTLS handshake on "
            f"port {gateway.port} within 1s"
        )

    def test_concurrent_probes_each_complete_their_own_handshake(self, serving_gateway):
        workers = 8
        barrier = threading.Barrier(workers)
        results: dict[int, bool] = {}
        lock = threading.Lock()

        def probe(index: int) -> None:
            barrier.wait()
            served = sandbox_mod.gateway_completes_mtls_handshake(timeout_s=5.0)
            with lock:
                results[index] = served

        threads = [threading.Thread(target=probe, args=(i,)) for i in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert results == {index: True for index in range(workers)}
        assert serving_gateway.recorded(workers) == [CLIENT_CN] * workers
