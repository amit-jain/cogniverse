"""The cluster's Helm release, compared with what an e2e session would deploy.

A session leaves the release alone when deploying would change nothing it
needs: the release already holds every value the session sets, was installed
from this checkout's chart and overlays, and runs this checkout's images.
Values the operator supplied beyond that stay as they are.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / "charts" / "cogniverse"
RELEASE = "cogniverse"
NAMESPACE = "cogniverse"
COMMAND_TIMEOUT_S = 120
PATHS_NAMED_PER_OBJECT = 6

ObjectKey = tuple[str, str, str, str]

# Each stored chart file as: name, byte length, then exactly that many bytes.
_CHART_FILES_TEMPLATE = (
    "{{ range .Release.Chart.Files }}"
    '{{ .Name }}{{ "\\n" }}{{ len .Data }}{{ "\\n" }}'
    '{{ printf "%s" .Data }}{{ "\\n" }}'
    "{{ end }}"
)

_WORKLOAD_KINDS = ("Deployment", "StatefulSet")

try:
    _YamlLoader = yaml.CSafeLoader
except AttributeError:
    _YamlLoader = yaml.SafeLoader


class ReleaseUnreadableError(RuntimeError):
    """The release could not be read, so nothing is known about its content."""


class ChartRenderError(RuntimeError):
    """The chart does not render with the values it was given."""


@dataclass(frozen=True)
class LiveRelease:
    status: str
    revision: int
    supplied_values: dict
    objects: dict[ObjectKey, dict]
    chart_files: dict[str, bytes]


def _run(command: list[str], what: str) -> bytes:
    try:
        result = subprocess.run(command, capture_output=True, timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReleaseUnreadableError(f"{what}: {exc}") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise ReleaseUnreadableError(f"{what} exited {result.returncode}: {stderr}")
    return result.stdout


def _helm(kube_context: str, *args: str) -> bytes:
    """Run one read; ``args`` leads with the subcommand words, options after."""
    target = ["helm", "--kube-context", kube_context, "-n", NAMESPACE]
    subcommand = []
    for arg in args:
        if arg.startswith("-"):
            break
        subcommand.append(arg)
    return _run([*target, *args], " ".join([*target, *subcommand]))


def _parsed_json(raw: bytes, what: str):
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ReleaseUnreadableError(f"{what} is not JSON: {exc}") from exc


def _listed_release(kube_context: str) -> dict | None:
    listed = _parsed_json(
        _helm(
            kube_context,
            "list",
            "--all",
            "--filter",
            f"^{RELEASE}$",
            "--output",
            "json",
        ),
        "helm list",
    )
    if not isinstance(listed, list) or len(listed) > 1:
        raise ReleaseUnreadableError(f"helm list named {listed!r} for {RELEASE}")
    if not listed:
        return None
    entry = listed[0]
    try:
        return {"status": entry["status"], "revision": int(entry["revision"])}
    except (KeyError, TypeError, ValueError) as exc:
        raise ReleaseUnreadableError(
            f"helm list entry has no status and revision: {sorted(entry)}"
        ) from exc


def object_key(document: dict) -> ObjectKey:
    metadata = document["metadata"]
    return (
        document["apiVersion"],
        document["kind"],
        metadata.get("namespace", ""),
        metadata["name"],
    )


def parsed_objects(text: str | bytes, what: str) -> dict[ObjectKey, dict]:
    """Manifest documents by apiVersion, kind, namespace and name."""
    objects: dict[ObjectKey, dict] = {}
    try:
        documents = [d for d in yaml.load_all(text, Loader=_YamlLoader) if d]
        for document in documents:
            key = object_key(document)
            if key in objects:
                raise ValueError(f"{' '.join(key)} appears twice")
            objects[key] = document
    except (yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise ReleaseUnreadableError(f"{what} is not a manifest: {exc}") from exc
    return objects


def stored_chart_files(framed: bytes) -> dict[str, bytes]:
    """The chart files a release was installed with, from the framed listing."""
    files: dict[str, bytes] = {}
    position = 0
    while position < len(framed):
        try:
            name_end = framed.index(b"\n", position)
            size_end = framed.index(b"\n", name_end + 1)
            size = int(framed[name_end + 1 : size_end])
        except ValueError as exc:
            raise ReleaseUnreadableError(
                f"stored chart files are not framed at byte {position}"
            ) from exc
        name = framed[position:name_end].decode()
        start = size_end + 1
        if framed[start + size : start + size + 1] != b"\n":
            raise ReleaseUnreadableError(
                f"stored chart file {name!r} does not end after {size} bytes"
            )
        files[name] = framed[start : start + size]
        position = start + size + 1
    return files


def read_live_release(kube_context: str) -> LiveRelease | None:
    """The installed release, or None when the namespace holds none.

    Raises ``ReleaseUnreadableError`` when any part cannot be read or the
    release changes while it is being read.
    """
    listed = _listed_release(kube_context)
    if listed is None:
        return None
    supplied = _parsed_json(
        _helm(kube_context, "get", "values", RELEASE, "--output", "json"),
        "helm get values",
    )
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise ReleaseUnreadableError(
            f"helm get values returned a {type(supplied).__name__}"
        )
    manifest = _helm(kube_context, "get", "manifest", RELEASE)
    hooks = _helm(kube_context, "get", "hooks", RELEASE)
    chart_files = stored_chart_files(
        _helm(kube_context, "get", "all", RELEASE, "--template", _CHART_FILES_TEMPLATE)
    )
    if _listed_release(kube_context) != listed:
        raise ReleaseUnreadableError(
            f"release {RELEASE} changed while it was being read "
            f"(was revision {listed['revision']}, {listed['status']})"
        )
    return LiveRelease(
        status=listed["status"],
        revision=listed["revision"],
        supplied_values=supplied,
        objects=parsed_objects(manifest + b"\n---\n" + hooks, "the release manifest"),
        chart_files=chart_files,
    )


def read_live_workloads(kube_context: str) -> dict[tuple[str, str], dict]:
    """The namespace's Deployments and StatefulSets by kind and name."""
    target = ["kubectl", "--context", kube_context, "-n", NAMESPACE, "get"]
    listed = _parsed_json(
        _run(
            [*target, "deployments,statefulsets", "-o", "json"],
            " ".join([*target, "deployments,statefulsets"]),
        ),
        "kubectl get deployments,statefulsets",
    )
    try:
        return {
            (item["kind"], item["metadata"]["name"]): item for item in listed["items"]
        }
    except (KeyError, TypeError) as exc:
        raise ReleaseUnreadableError(
            f"kubectl get deployments,statefulsets returned no items: {exc}"
        ) from exc


def render_release(
    chart: Path,
    values_files: Sequence[Path],
    set_overrides: dict[str, str],
) -> dict[ObjectKey, dict]:
    """What installing ``chart`` with these inputs would apply."""
    command = ["helm", "template", RELEASE, str(chart), "--namespace", NAMESPACE]
    for values in values_files:
        command.extend(["-f", str(values)])
    for key, value in set_overrides.items():
        command.extend(["--set", f"{key}={value}"])
    rendered = subprocess.run(
        command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S
    )
    if rendered.returncode != 0:
        errors = [
            line.removeprefix("Error: ")
            for line in rendered.stderr.splitlines()
            if line.startswith("Error: ")
        ]
        raise ChartRenderError(errors[0] if errors else rendered.stderr.strip())
    return parsed_objects(rendered.stdout, "the rendered chart")


def _differing_paths(expected, live, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(live, dict):
        paths: list[str] = []
        for key in sorted(set(expected) | set(live)):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in live:
                paths.append(child)
            else:
                paths.extend(_differing_paths(expected[key], live[key], child))
        return paths
    if isinstance(expected, list) and isinstance(live, list):
        if len(expected) != len(live):
            return [path]
        paths = []
        for index, (want, got) in enumerate(zip(expected, live)):
            paths.extend(_differing_paths(want, got, f"{path}[{index}]"))
        return paths
    return [] if expected == live else [path]


def _named(key: ObjectKey) -> str:
    return f"{key[1]} {key[3]}"


def object_differences(
    rendered: dict[ObjectKey, dict], live: dict[ObjectKey, dict]
) -> list[str]:
    """Each object the render and the release disagree on, by field path.

    Paths only, never values: manifests carry Secret data and tokens.
    """
    differences = [
        f"{_named(key)} is not in the release"
        for key in sorted(set(rendered) - set(live))
    ]
    differences += [
        f"{_named(key)} is in the release only"
        for key in sorted(set(live) - set(rendered))
    ]
    for key in sorted(set(rendered) & set(live)):
        paths = _differing_paths(rendered[key], live[key])
        if not paths:
            continue
        named = ", ".join(paths[:PATHS_NAMED_PER_OBJECT])
        more = len(paths) - PATHS_NAMED_PER_OBJECT
        differences.append(
            f"{_named(key)} differs at {named}"
            + (f" and {more} more" if more > 0 else "")
        )
    return differences


def changed_overlays(
    release: LiveRelease, chart_root: Path, overlays: Sequence[Path]
) -> list[str]:
    """Overlays whose content differs from the copy the release was installed with.

    The release records its supplied values merged, so a later edit to an
    overlay is invisible in them; the chart copy stored with the release is
    what tells an edited overlay from an operator's own value.
    """
    changed = []
    for overlay in overlays:
        name = overlay.relative_to(chart_root).as_posix()
        stored = release.chart_files.get(name)
        if stored is None:
            changed.append(f"{name} is not in the chart the release was installed from")
            continue
        try:
            same = yaml.load(stored, Loader=_YamlLoader) == yaml.load(
                overlay.read_bytes(), Loader=_YamlLoader
            )
        except yaml.YAMLError as exc:
            raise ReleaseUnreadableError(f"{name} is not YAML: {exc}") from exc
        if not same:
            changed.append(f"{name} changed since the release was installed")
    return changed


def _images(workload: dict) -> dict[str, str]:
    pod = workload["spec"]["template"]["spec"]
    return {
        container["name"]: container["image"]
        for container in [*pod.get("initContainers", []), *pod["containers"]]
    }


def workload_differences(
    rendered: dict[ObjectKey, dict], workloads: dict[tuple[str, str], dict]
) -> list[str]:
    """Rendered workloads the cluster does not run with the rendered images.

    A workload scaled to zero is the operator's to hold; one still replacing
    pods is not yet the release it claims to be.
    """
    differences = []
    for key in sorted(rendered):
        _, kind, _, name = key
        if kind not in _WORKLOAD_KINDS:
            continue
        live = workloads.get((kind, name))
        if live is None:
            differences.append(f"{kind} {name} is not in the cluster")
            continue
        if _images(live) != _images(rendered[key]):
            differences.append(
                f"{kind} {name} runs other images than this checkout renders"
            )
            continue
        replicas = live["spec"].get("replicas", 1)
        status = live.get("status", {})
        if (
            status.get("observedGeneration") != live["metadata"].get("generation")
            or status.get("replicas", 0) != replicas
            or status.get("updatedReplicas", 0) != replicas
        ):
            differences.append(f"{kind} {name} is still rolling out")
    return differences


def reuse_problems(
    release: LiveRelease,
    *,
    chart_root: Path,
    overlays: Sequence[Path],
    rendered: dict[ObjectKey, dict],
    workloads: dict[tuple[str, str], dict],
) -> list[str]:
    """Why a session cannot leave this release as it is; empty when it can.

    ``rendered`` is this checkout's chart rendered with the session's overlays,
    the release's own supplied values and the session's overrides on top.
    """
    if release.status != "deployed":
        return [f"the release is {release.status}, not deployed"]
    return [
        *changed_overlays(release, chart_root, overlays),
        *object_differences(rendered, release.objects),
        *workload_differences(rendered, workloads),
    ]


def session_inputs(
    session_overrides: dict[str, str],
) -> tuple[list[Path], Callable[[Path], dict[str, str]]]:
    """The overlays a session composes and its ``--set`` values over a release.

    The image tags follow the sidecars enabled by the overlays, the release's
    own supplied values and the session's overrides together, so a sidecar the
    operator enabled is held to this checkout's image as well.
    """
    from cogniverse_cli.images import dev_image_set_values

    from tests.e2e.deployment.conftest import (
        _extra_set_enablement_overlay,
        deployment_helm_inputs,
    )

    inputs = deployment_helm_inputs(REPO_ROOT, extra_set=session_overrides)
    enablement = _extra_set_enablement_overlay(session_overrides)

    def set_overrides(supplied_values: Path) -> dict[str, str]:
        enabled_by = [*inputs["helm_values"], supplied_values]
        if enablement is not None:
            enabled_by.append(enablement)
        return {
            **inputs["helm_set_overrides"],
            **dev_image_set_values(
                REPO_ROOT,
                torch_backend=inputs["backend"],
                values_files=enabled_by,
                versions=inputs["image_versions"],
            ),
        }

    return inputs["helm_values"], set_overrides


def session_reuse_problems(
    kube_context: str,
    *,
    overlays: Sequence[Path],
    set_overrides: Callable[[Path], dict[str, str]],
    chart: Path = CHART,
) -> list[str]:
    """Read the release and say why a session must deploy over it, if at all.

    ``overlays`` are the overlays of ``chart`` the session composes;
    ``set_overrides`` returns the session's ``--set`` values given the file
    holding the release's own supplied values, which decide the sidecars whose
    image tags it pins.
    """
    release = read_live_release(kube_context)
    if release is None:
        return ["no release is installed"]
    if release.status != "deployed":
        return [f"the release is {release.status}, not deployed"]
    with tempfile.TemporaryDirectory(prefix="cogniverse-release-") as scratch:
        recorded = Path(scratch) / "supplied-values.yaml"
        recorded.write_text(yaml.safe_dump(release.supplied_values), encoding="utf-8")
        try:
            rendered = render_release(
                chart, [*overlays, recorded], set_overrides(recorded)
            )
        except ChartRenderError as exc:
            return [
                f"this checkout's chart does not render over the release's values: {exc}"
            ]
    return reuse_problems(
        release,
        chart_root=chart,
        overlays=overlays,
        rendered=rendered,
        workloads=read_live_workloads(kube_context),
    )


def stale_cluster_state(
    stale_detail: str,
    *,
    shipped_settings_tests: Sequence[str],
    reuse_problems: Callable[[], list[str]],
) -> tuple[str, str]:
    """Decide a cluster the session did not stamp by the release it runs.

    ``reusable`` when deploying would change nothing the session needs,
    ``stale`` naming each difference otherwise, ``unhealthy`` when the release
    cannot be read. Tests that need the shipped settings always get a deploy.
    """
    if shipped_settings_tests:
        return (
            "stale",
            f"{stale_detail}; {len(shipped_settings_tests)} selected tests need "
            f"the shipped settings, first {shipped_settings_tests[0]}",
        )
    try:
        problems = reuse_problems()
    except ReleaseUnreadableError as exc:
        return "unhealthy", f"the Helm release could not be read: {exc}"
    if problems:
        return "stale", f"{stale_detail}; {'; '.join(problems)}"
    return "reusable", ""
