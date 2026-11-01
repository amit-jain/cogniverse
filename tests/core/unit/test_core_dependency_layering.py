"""Core sits below the evaluation stack: evaluation builds on core,
foundation and sdk, and core depends on none of the layers above it."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

pytestmark = [pytest.mark.unit]


def _firstparty_deps(dist: str) -> set[str]:
    pyproject = REPO / "libs" / dist.replace("cogniverse-", "") / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    return {
        d.split(">")[0].split("=")[0].split("[")[0].strip()
        for d in data.get("project", {}).get("dependencies", [])
        if d.startswith("cogniverse-")
    }


def test_core_does_not_depend_on_evaluation():
    assert "cogniverse-evaluation" not in _firstparty_deps("cogniverse-core")


def test_evaluation_depends_on_core_direction_is_downward():
    assert _firstparty_deps("cogniverse-evaluation") == {
        "cogniverse-core",
        "cogniverse-foundation",
        "cogniverse-sdk",
    }
    assert _firstparty_deps("cogniverse-core") == {
        "cogniverse-foundation",
        "cogniverse-sdk",
    }
