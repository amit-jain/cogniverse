"""ColPali's own tests are collected only where ColPali is enabled."""

import os
from pathlib import Path

import pytest

from tests.fixtures.colpali_opt_in import CHART, colpali_enabled, host_values_files

REPO_ROOT = Path(__file__).resolve().parents[3]

pytest_plugins = ["pytester"]

ON = "inference:\n  vllm_colpali:\n    enabled: true\n"
OFF = "inference:\n  vllm_colpali:\n    enabled: false\n"
SILENT = "inference:\n  vllm_asr:\n    enabled: true\n"


def _run(pytester, monkeypatch, *flags):
    pytester.makepyfile(
        test_marked=(
            "import pytest\n\n"
            "@pytest.mark.colpali\n"
            "def test_colpali_itself():\n"
            "    pass\n\n"
            "def test_shared_behaviour():\n"
            "    pass\n"
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])),
    )
    monkeypatch.setenv("COGNIVERSE_TORCH_BACKEND", "rocm")
    result = pytester.runpytest_subprocess(
        "-p",
        "tests.fixtures.colpali_opt_in",
        "-p",
        "no:cacheprovider",
        "--strict-markers",
        "-v",
        *flags,
    )
    ran = [
        line.split("::")[1].split()[0]
        for line in result.outlines
        if line.startswith("test_marked.py::")
    ]
    return result.parseoutcomes(), ran


def test_with_colpali_off_only_the_unmarked_test_is_collected(pytester, monkeypatch):
    outcomes, ran = _run(pytester, monkeypatch)
    assert ran == ["test_shared_behaviour"]
    assert outcomes == {"passed": 1, "deselected": 1}


def test_with_colpali_on_the_marked_test_runs_too(pytester, monkeypatch):
    outcomes, ran = _run(pytester, monkeypatch, "--colpali")
    assert ran == ["test_colpali_itself", "test_shared_behaviour"]
    assert outcomes == {"passed": 2}


@pytest.mark.parametrize(
    "layers, enabled",
    [
        ([OFF], False),
        ([OFF, ON], True),
        ([ON, OFF], False),
        ([ON, SILENT], True),
        ([SILENT], False),
    ],
    ids=["off", "overlay-on", "overlay-off", "overlay-silent", "never-set"],
)
def test_the_setting_is_the_last_one_the_values_files_give(tmp_path, layers, enabled):
    files = []
    for i, text in enumerate(layers):
        files.append(tmp_path / f"values{i}.yaml")
        files[-1].write_text(text)
    assert colpali_enabled(files) is enabled


@pytest.mark.parametrize("device", ["cpu", "cuda", "rocm"])
def test_no_shipped_overlay_enables_colpali(monkeypatch, device):
    monkeypatch.setenv("COGNIVERSE_TORCH_BACKEND", device)
    files = host_values_files()
    assert files == [CHART / "values.yaml", CHART / f"values.{device}.yaml"]
    assert colpali_enabled(files) is False


def test_the_session_loads_the_plugin(request):
    assert request.config.pluginmanager.hasplugin("tests.fixtures.colpali_opt_in")
