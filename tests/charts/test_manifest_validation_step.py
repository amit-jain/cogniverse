"""The chart check's manifest validation step outlasts a schema registry outage.

kubeconform downloads each Kubernetes schema it validates against. A download
the registry refuses is retried with the fetched schemas kept; a manifest that
is invalid fails on the first run.
"""

from __future__ import annotations

import os
import pathlib
import stat
import subprocess

import pytest
import yaml

WORKFLOW = (
    pathlib.Path(__file__).resolve().parents[2]
    / ".github"
    / "workflows"
    / "chart-validation.yml"
)
STEP_NAME = "helm template + kubeconform"
DOWNLOAD_FAILURE = (
    "/tmp/rendered.yaml - Service cogniverse failed validation: "
    "failed downloading schema at https://example.invalid/service-v1.json"
)
INVALID_MANIFEST = (
    "/tmp/rendered.yaml - Service cogniverse is invalid: "
    "problem validating schema. Check JSON formatting"
)


def _validation_script(scratch: pathlib.Path) -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["chart-validation"]["steps"]
    (script,) = [step["run"] for step in steps if step.get("name") == STEP_NAME]
    return script.replace("/tmp/", f"{scratch}/")


def _executable(path: pathlib.Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _run_step(tmp_path: pathlib.Path, outcomes: list[tuple[int, str]]):
    """Run the step with a kubeconform whose n-th call ends as ``outcomes[n]``.

    kubeconform is a stand-in here: the step fixes its schema registry, so a
    refused download cannot be produced against the real binary on demand.
    """
    scratch = tmp_path / "scratch"
    bin_dir = tmp_path / "bin"
    replies = tmp_path / "replies"
    for directory in (scratch, bin_dir, replies):
        directory.mkdir()
    for index, (status, output) in enumerate(outcomes, start=1):
        (replies / f"{index}.status").write_text(str(status), encoding="utf-8")
        (replies / f"{index}.out").write_text(f"{output}\n", encoding="utf-8")

    _executable(bin_dir / "helm", "#!/bin/bash\necho 'kind: Service'\n")
    _executable(
        bin_dir / "sleep",
        f'#!/bin/bash\necho "$1" >> {tmp_path}/sleeps\n',
    )
    _executable(
        bin_dir / "kubeconform",
        "#!/bin/bash\n"
        f'echo "$*" >> {tmp_path}/calls\n'
        f"n=$(wc -l < {tmp_path}/calls)\n"
        f"cat {replies}/$n.out\n"
        f"exit $(cat {replies}/$n.status)\n",
    )
    result = subprocess.run(
        ["bash", "-e", "-c", _validation_script(scratch)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        cwd=WORKFLOW.parents[2],
    )
    calls = (tmp_path / "calls").read_text(encoding="utf-8").splitlines()
    sleeps_file = tmp_path / "sleeps"
    sleeps = (
        sleeps_file.read_text(encoding="utf-8").split() if sleeps_file.exists() else []
    )
    return result, calls, sleeps, scratch


def _expected_call(scratch: pathlib.Path) -> str:
    return (
        "--strict --ignore-missing-schemas --summary "
        f"-cache {scratch}/kubeconform-cache {scratch}/rendered.yaml"
    )


def test_a_refused_schema_download_is_retried_until_it_succeeds(tmp_path):
    result, calls, sleeps, scratch = _run_step(
        tmp_path,
        [(1, DOWNLOAD_FAILURE), (1, DOWNLOAD_FAILURE), (0, "Summary: Valid: 1")],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == [_expected_call(scratch)] * 3
    assert sleeps == ["20", "40"]
    assert result.stdout.splitlines() == [
        DOWNLOAD_FAILURE,
        "schema download failed on attempt 1/5",
        DOWNLOAD_FAILURE,
        "schema download failed on attempt 2/5",
        "Summary: Valid: 1",
    ]
    assert (scratch / "kubeconform-cache").is_dir()


def test_an_invalid_manifest_fails_on_the_first_run(tmp_path):
    result, calls, sleeps, scratch = _run_step(tmp_path, [(1, INVALID_MANIFEST)])

    assert result.returncode == 1
    assert calls == [_expected_call(scratch)]
    assert sleeps == []
    assert result.stdout.splitlines() == [INVALID_MANIFEST]


@pytest.mark.parametrize("status", [1, 3])
def test_a_registry_that_never_serves_fails_after_five_runs(tmp_path, status):
    result, calls, sleeps, scratch = _run_step(
        tmp_path, [(status, DOWNLOAD_FAILURE)] * 5
    )

    assert result.returncode == status
    assert calls == [_expected_call(scratch)] * 5
    assert sleeps == ["20", "40", "60", "80"]
    assert result.stdout.splitlines()[-1] == "schema download failed on attempt 5/5"
