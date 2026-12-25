"""First-party image tags follow the release/dev scheme.

Base ``values.yaml`` ships the release tag ``<appVersion>`` with
``pullPolicy: IfNotPresent`` (a clean cluster pulls from the registry); the k3s
dev overlay swaps in the locally-built ``<appVersion>-dev`` tag with
``pullPolicy: Never`` (``cogniverse up`` builds + imports these). No first-party
image may carry the old floating ``:dev`` / ``:0.1.0`` tags, and the tag tracks
Chart.yaml ``appVersion`` so a version bump flows through everywhere.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"
APP_VERSION = str(yaml.safe_load((CHART_PATH / "Chart.yaml").read_text())["appVersion"])

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


def _render(*set_args: str, values: str | None = None) -> list[dict]:
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        # The chart fail-fasts if qualityMonitor.tenantId is empty (a value the
        # deploy overlay normally supplies); pin a placeholder so images are the
        # only variable under test.
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
    ]
    if values is not None:
        cmd.extend(["-f", str(CHART_PATH / values)])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


def _first_party_images(docs: list[dict]) -> list[tuple[str, str | None]]:
    """Every (image, pullPolicy) for a first-party (``cogniverse/*``) container,
    walking the rendered manifests recursively — Deployments, StatefulSets,
    Jobs, and the Argo Workflow/CronWorkflow templates nest container specs at
    different depths."""
    found: list[tuple[str, str | None]] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            image = node.get("image")
            if isinstance(image, str) and image.startswith("cogniverse/"):
                found.append((image, node.get("imagePullPolicy")))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for doc in docs:
        walk(doc)
    return found


def _container_images(docs: list[dict], name: str) -> list[tuple[str, str | None]]:
    """(image, pullPolicy) of every rendered container called ``name``."""
    found: list[tuple[str, str | None]] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("name") == name and isinstance(node.get("image"), str):
                found.append((node["image"], node.get("imagePullPolicy")))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for doc in docs:
        walk(doc)
    return found


@pytest.mark.unit
class TestMessagingGatewayRunsTheRuntimeImage:
    """The messaging gateway's code ships in the runtime image, so its pod
    runs the image the deploy builds for the runtime, whatever the backend."""

    def test_disabled_renders_no_gateway(self) -> None:
        assert _container_images(_render(), "messaging-gateway") == []

    def test_base_runs_the_release_runtime_image(self) -> None:
        docs = _render("messaging.enabled=true")
        assert _container_images(docs, "messaging-gateway") == [
            (f"cogniverse/runtime-cuda:{APP_VERSION}", "IfNotPresent")
        ]
        assert _container_images(docs, "runtime") == [
            (f"cogniverse/runtime-cuda:{APP_VERSION}", "IfNotPresent")
        ]

    def test_a_backend_build_runs_that_backends_image_at_the_deployed_tag(
        self,
    ) -> None:
        docs = _render(
            "messaging.enabled=true",
            "runtime.backend=rocm",
            "runtime.imagesByBackend.rocm.tag=0.1.dev7-gabc1234",
            values="values.k3s.yaml",
        )
        assert _container_images(docs, "messaging-gateway") == [
            ("cogniverse/runtime-rocm:0.1.dev7-gabc1234", "Never")
        ]
        assert _container_images(docs, "runtime") == [
            ("cogniverse/runtime-rocm:0.1.dev7-gabc1234", "Never")
        ]


@pytest.mark.unit
class TestFirstPartyTagScheme:
    def test_base_ships_release_tag_and_pulls(self) -> None:
        images = _first_party_images(_render())
        assert images, "no first-party images rendered in the base chart"
        for image, policy in images:
            assert image.endswith(f":{APP_VERSION}"), (
                f"{image} is not the release tag :{APP_VERSION}"
            )
            assert policy == "IfNotPresent", (
                f"{image} pullPolicy {policy!r} != IfNotPresent (prod must pull)"
            )

    def test_k3s_overlay_uses_dev_tag_and_never_pulls(self) -> None:
        images = _first_party_images(_render(values="values.k3s.yaml"))
        assert images, "no first-party images rendered under values.k3s.yaml"
        for image, policy in images:
            assert image.endswith(f":{APP_VERSION}-dev"), (
                f"{image} is not the dev tag :{APP_VERSION}-dev"
            )
            assert policy == "Never", (
                f"{image} pullPolicy {policy!r} != Never (k3d uses local builds)"
            )

    def test_no_bare_floating_dev_tag(self) -> None:
        """The old bare ``:dev`` floating tag must never return — every
        first-party image carries the versioned release/dev tag (asserted
        above). ``<version>-dev`` ends in ``-dev``, not ``:dev``, so only a
        bare ``image:dev`` trips this."""
        for values in (None, "values.k3s.yaml"):
            images = _first_party_images(_render(values=values))
            stray = [i for i, _ in images if i.endswith(":dev")]
            assert not stray, f"bare floating :dev tag ({values}): {stray}"

    def test_face_embed_enable_path_matches_built_image(self) -> None:
        """Flipping the face_embed sidecar on renders the tag ``build_images``
        produces: the locally-built ``-dev`` image under k3s, the release image
        for a registry pull in base."""
        dev = _first_party_images(
            _render("inference.face_embed.enabled=true", values="values.k3s.yaml")
        )
        assert (f"cogniverse/face-embed:{APP_VERSION}-dev", "Never") in dev

        prod = _first_party_images(_render("inference.face_embed.enabled=true"))
        assert (f"cogniverse/face-embed:{APP_VERSION}", "IfNotPresent") in prod


class TestAppVersionLabelSanitation:
    """Dev appVersions carry PEP 440 '+' local segments; every label the
    chart stamps from them must stay a valid Kubernetes label value or the
    first pre-upgrade hook rejects the whole release."""

    def test_plus_in_app_version_renders_valid_labels(self, tmp_path) -> None:
        import subprocess

        packaged = subprocess.run(
            [
                "helm",
                "package",
                str(CHART_PATH),
                "--version",
                "0.1.0-dev.1+gabc123",
                "--app-version",
                "0.1.dev1+gabc123",
                "-d",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert packaged.returncode == 0, packaged.stderr
        tgz = packaged.stdout.strip().rsplit(": ", 1)[-1]
        rendered = subprocess.run(
            [
                "helm",
                "template",
                "cogniverse",
                tgz,
                "--set",
                "runtime.qualityMonitor.tenantId=test-tenant",
            ],
            capture_output=True,
            text=True,
        )
        assert rendered.returncode == 0, rendered.stderr
        offending = [
            line.strip()
            for line in rendered.stdout.splitlines()
            if "app.kubernetes.io/version" in line and "+" in line
        ]
        assert offending == [], offending[:3]
