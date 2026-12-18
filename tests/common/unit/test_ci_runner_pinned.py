"""Every CI job names the runner image and the Python its lock was resolved for.

``runs-on: ubuntu-latest`` moves to a new distribution under a commit that
changed nothing: a browser installer that does not support the new release
fails every job that needs it, and a job that leaves Python to uv gets the
newest interpreter ``requires-python`` allows instead of the one the lock
covers. A job names a versioned image, and a job that runs uv sets up the
lock's Python first.
"""

from __future__ import annotations

import pathlib
import re
import tomllib

import yaml

REPO = pathlib.Path(__file__).resolve().parents[3]
WORKFLOW_DIR = REPO / ".github" / "workflows"

_LOCK_PYTHON = re.compile(r"python_full_version\s*==\s*'(\d+\.\d+)\.\*'")
_UV_COMMAND = re.compile(r"(?m)^\s*(?:[A-Z_][A-Z0-9_]*=\S*\s+)*uv\s+(sync|run|pip)\b")


def lock_python(pyproject_text: str) -> str | None:
    """The one ``major.minor`` every ``[tool.uv] environments`` entry names."""
    environments = (
        tomllib.loads(pyproject_text)
        .get("tool", {})
        .get("uv", {})
        .get("environments", [])
    )
    versions = {
        match.group(1)
        for environment in environments
        for match in [_LOCK_PYTHON.search(environment)]
        if match
    }
    if len(versions) != 1 or len(environments) == 0:
        return None
    if any(not _LOCK_PYTHON.search(environment) for environment in environments):
        return None
    return versions.pop()


def _labels(runs_on) -> list[str]:
    if isinstance(runs_on, str):
        return [runs_on]
    if isinstance(runs_on, list):
        return [str(label) for label in runs_on]
    if isinstance(runs_on, dict):
        return _labels(runs_on.get("labels", []))
    return []


def floating_runner_violations(name: str, workflow: dict) -> list[str]:
    """Jobs whose ``runs-on`` names an image that moves (``*-latest``)."""
    findings = []
    for job_name, job in (workflow.get("jobs") or {}).items():
        for label in _labels(job.get("runs-on")):
            if label.endswith("-latest"):
                findings.append(f"{name} job {job_name}: runs-on {label}")
    return findings


def _python_versions(step: dict, job: dict) -> list[str]:
    """What a ``setup-python`` step installs, with a matrix reference expanded."""
    version = str((step.get("with") or {}).get("python-version", ""))
    reference = re.fullmatch(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", version)
    if reference is None:
        return [version]
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    return [str(value) for value in matrix.get(reference.group(1), [])]


def python_setup_violations(name: str, workflow: dict, python: str) -> list[str]:
    """Jobs that run uv before setting up exactly ``python``."""
    findings = []
    for job_name, job in (workflow.get("jobs") or {}).items():
        installed: list[str] | None = None
        for index, step in enumerate(job.get("steps") or []):
            if not isinstance(step, dict):
                continue
            if str(step.get("uses", "")).startswith("actions/setup-python@"):
                installed = _python_versions(step, job)
            if not _UV_COMMAND.search(str(step.get("run", ""))):
                continue
            if installed != [python]:
                findings.append(
                    f"{name} job {job_name} step {index}: uv runs on Python "
                    f"{installed}, the lock covers {python}"
                )
            break
    return findings


def _workflows() -> dict[str, dict]:
    return {
        path.name: yaml.safe_load(path.read_text())
        for path in sorted(WORKFLOW_DIR.glob("*.yml"))
    }


def test_no_job_runs_on_a_moving_runner_image():
    workflows = _workflows()
    assert len(workflows) == len(list(WORKFLOW_DIR.glob("*.yml")))
    assert [
        finding
        for name, workflow in workflows.items()
        for finding in floating_runner_violations(name, workflow)
    ] == []


def test_every_job_that_runs_uv_sets_up_the_locks_python_first():
    python = lock_python((REPO / "pyproject.toml").read_text())
    assert python == "3.12"
    assert [
        finding
        for name, workflow in _workflows().items()
        for finding in python_setup_violations(name, workflow, python)
    ] == []


def test_detector_flags_each_moving_runner_form():
    workflow = yaml.safe_load(
        """
        jobs:
          plain:
            runs-on: ubuntu-latest
          listed:
            runs-on: [self-hosted, macos-latest]
          labelled:
            runs-on:
              group: big
              labels: [windows-latest]
          pinned:
            runs-on: ubuntu-24.04
          pinned-list:
            runs-on: [self-hosted, ubuntu-24.04]
        """
    )
    assert floating_runner_violations("ci.yml", workflow) == [
        "ci.yml job plain: runs-on ubuntu-latest",
        "ci.yml job listed: runs-on macos-latest",
        "ci.yml job labelled: runs-on windows-latest",
    ]


def test_detector_flags_uv_without_the_locks_python():
    workflow = yaml.safe_load(
        """
        jobs:
          no-python:
            steps:
              - uses: astral-sh/setup-uv@v5
              - run: uv sync --all-packages
          python-after-uv:
            steps:
              - run: |
                  echo start
                  FOO=1 uv run --no-sync pytest
              - uses: actions/setup-python@v4
                with:
                  python-version: '3.12'
          other-python:
            steps:
              - uses: actions/setup-python@v4
                with:
                  python-version: '3.13'
              - run: uv pip install build
          matrix-two:
            strategy:
              matrix:
                python-version: ['3.12', '3.13']
            steps:
              - uses: actions/setup-python@v4
                with:
                  python-version: ${{ matrix.python-version }}
              - run: uv sync
          matrix-one:
            strategy:
              matrix:
                python-version: ['3.12']
            steps:
              - uses: actions/setup-python@v4
                with:
                  python-version: ${{ matrix.python-version }}
              - run: uv sync
          pinned:
            steps:
              - uses: actions/setup-python@v4
                with:
                  python-version: '3.12'
              - run: uv sync
          no-uv:
            steps:
              - run: helm lint charts/cogniverse
              - run: echo "uv sync is not run here"
        """
    )
    assert python_setup_violations("ci.yml", workflow, "3.12") == [
        "ci.yml job no-python step 1: uv runs on Python None, the lock covers 3.12",
        "ci.yml job python-after-uv step 0: uv runs on Python None, the lock "
        "covers 3.12",
        "ci.yml job other-python step 1: uv runs on Python ['3.13'], the lock "
        "covers 3.12",
        "ci.yml job matrix-two step 1: uv runs on Python ['3.12', '3.13'], the "
        "lock covers 3.12",
    ]


def test_lock_python_is_the_single_version_every_environment_names():
    def pyproject(*environments: str) -> str:
        listed = ", ".join(f'"{environment}"' for environment in environments)
        return f"[tool.uv]\nenvironments = [{listed}]\n"

    linux = "sys_platform == 'linux' and python_full_version == '3.12.*'"
    mac = "sys_platform == 'darwin' and python_full_version == '3.12.*'"
    assert lock_python(pyproject(linux, mac)) == "3.12"
    assert lock_python(pyproject(linux, mac.replace("3.12", "3.13"))) is None
    assert lock_python(pyproject(linux, "sys_platform == 'darwin'")) is None
    assert lock_python("[tool.uv]\n") is None
