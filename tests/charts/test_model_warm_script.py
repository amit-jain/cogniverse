"""The model-warm init container's script, run as rendered: it finds each
pinned checkpoint, the model and its draft, in the model cache, and fails
when one is missing and the Hub is offline."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

CHART_PATH = Path(__file__).resolve().parents[2] / "charts" / "cogniverse"
PINS = ("MODEL", "REVISION", "DRAFT_MODEL", "DRAFT_REVISION")


def _answer_pod_warm() -> tuple[str, dict[str, str]]:
    rendered = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "-f",
            str(CHART_PATH / "values.k3s.yaml"),
            "-f",
            str(CHART_PATH / "values.rocm.yaml"),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (deployment,) = [
        d
        for d in yaml.safe_load_all(rendered)
        if d
        and d.get("kind") == "Deployment"
        and d["metadata"]["name"] == "cogniverse-vllm-llm-student"
    ]
    (warm,) = [
        c
        for c in deployment["spec"]["template"]["spec"]["initContainers"]
        if c["name"] == "model-warm"
    ]
    return warm["args"][0], {e["name"]: e.get("value") for e in warm["env"]}


def _cached(hf_home: Path, repo: str, revision: str) -> Path:
    snapshot = (
        hf_home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    return snapshot


def _warm(code: str, pins: dict[str, str], hf_home: Path):
    return subprocess.run(
        [sys.executable, "-c", code],
        env={
            "PATH": os.environ["PATH"],
            "HF_HOME": str(hf_home),
            "HF_HUB_OFFLINE": "1",
            **{name: pins[name] for name in PINS},
        },
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_model_warm_finds_the_model_and_its_draft_in_the_cache(tmp_path) -> None:
    code, pins = _answer_pod_warm()
    main = _cached(tmp_path, pins["MODEL"], pins["REVISION"])
    draft = _cached(tmp_path, pins["DRAFT_MODEL"], pins["DRAFT_REVISION"])

    result = _warm(code, pins, tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"model-warm found {pins['MODEL']}@{pins['REVISION']} in the cache at {main}",
        f"model-warm found {pins['DRAFT_MODEL']}@{pins['DRAFT_REVISION']} "
        f"in the cache at {draft}",
    ]


def test_model_warm_fails_when_the_draft_is_missing_offline(tmp_path) -> None:
    code, pins = _answer_pod_warm()
    main = _cached(tmp_path, pins["MODEL"], pins["REVISION"])

    result = _warm(code, pins, tmp_path)

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"model-warm found {pins['MODEL']}@{pins['REVISION']} in the cache at {main}",
    ]
    assert pins["DRAFT_MODEL"] not in result.stdout
    assert "LocalEntryNotFoundError" in result.stderr.splitlines()[-1]
