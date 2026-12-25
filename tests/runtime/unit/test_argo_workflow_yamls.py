"""Lint coverage for the Argo templates in ``workflows/``.

The directory holds exactly the on-demand templates; scheduled jobs are the
chart's. Each file declares one ``WorkflowTemplate``, so the documented
``kubectl apply -f`` accepts it, and carries no placeholder bash markers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[3] / "workflows"


def _list_workflow_files() -> list[Path]:
    return sorted(WORKFLOWS_DIR.glob("*.yaml"))


def test_the_directory_holds_one_template_per_on_demand_job() -> None:
    declared = {
        path.name: [
            (doc["kind"], doc["metadata"]["name"])
            for doc in yaml.safe_load_all(path.read_text())
        ]
        for path in _list_workflow_files()
    }

    assert declared == {
        "tenant-provisioning.yaml": [("WorkflowTemplate", "tenant-provisioning")],
        "video-ingestion.yaml": [("WorkflowTemplate", "video-ingestion")],
    }


@pytest.mark.parametrize(
    "manifest_path",
    _list_workflow_files(),
    ids=lambda p: p.name,
)
def test_manifest_parses_as_yaml(manifest_path: Path) -> None:
    body = manifest_path.read_text()
    # ``yaml.safe_load_all`` because the file may contain multiple docs.
    docs = list(yaml.safe_load_all(body))
    assert docs, f"{manifest_path.name} contains no documents"
    for doc in docs:
        assert isinstance(doc, dict), (
            f"{manifest_path.name} top-level doc is not a mapping: {type(doc).__name__}"
        )


@pytest.mark.parametrize(
    "manifest_path",
    _list_workflow_files(),
    ids=lambda p: p.name,
)
def test_manifest_declares_known_argo_kind(manifest_path: Path) -> None:
    """Every manifest is a ``WorkflowTemplate``. The
    documented ``kubectl apply -f`` refuses a file holding a one-off
    ``Workflow``, whose name is generated."""
    body = manifest_path.read_text()
    for doc in yaml.safe_load_all(body):
        if not isinstance(doc, dict):
            continue
        kind = doc.get("kind", "")
        assert kind == "WorkflowTemplate", (
            f"{manifest_path.name} declares unexpected kind={kind!r}"
        )


def _specs() -> list:
    return [
        pytest.param(yaml.safe_load(path.read_text())["spec"], id=path.name)
        for path in _list_workflow_files()
    ]


@pytest.mark.parametrize("spec", _specs())
def test_every_parameter_used_is_declared_and_every_one_declared_is_used(
    spec: dict,
) -> None:
    """Argo refuses a run naming an undeclared parameter; an unused one is a
    setting that changes nothing."""
    used = set(re.findall(r"\{\{workflow\.parameters\.([\w-]+)\}\}", yaml.dump(spec)))

    assert used == {p["name"] for p in spec["arguments"]["parameters"]}


@pytest.mark.parametrize("spec", _specs())
def test_the_entrypoint_reaches_exactly_the_templates_declared(spec: dict) -> None:
    templates = {template["name"]: template for template in spec["templates"]}
    reached: set[str] = set()
    pending = [spec["entrypoint"]]
    while pending:
        name = pending.pop()
        reached.add(name)
        pending += [
            step["template"]
            for group in templates.get(name, {}).get("steps", [])
            for step in group
        ]
    if "onExit" in spec:
        reached.add(spec["onExit"])

    assert reached == set(templates)


@pytest.mark.parametrize(
    "manifest_path",
    _list_workflow_files(),
    ids=lambda p: p.name,
)
def test_no_left_in_todo_placeholders_in_embedded_bash(manifest_path: Path) -> None:
    """Catches literal ``# Add actual <X> command`` placeholders."""
    body = manifest_path.read_text()
    forbidden_markers = (
        "# Add actual",
        "# TODO: replace",
        "# FIXME",
        "# XXX placeholder",
    )
    offending = [m for m in forbidden_markers if m in body]
    assert not offending, (
        f"{manifest_path.name} carries placeholder markers {offending} — "
        "ship a real command or remove the section."
    )
