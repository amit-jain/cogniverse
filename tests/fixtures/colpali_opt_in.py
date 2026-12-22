"""Collect tests marked ``colpali`` only where ColPali is enabled.

ColPali is an opt-in service. Its own tests run when the chart values this
host deploys with turn it on (``inference.vllm_colpali.enabled`` in
``values.yaml`` or the device's overlay), or when the session asks for them
with ``--colpali``. Otherwise they are deselected.

A test of the whole shipped catalogue refers to ColPali's part of it as
``COLPALI_PROFILES`` and ``COLPALI_SCHEMAS``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import yaml

MARKER = "colpali"
SERVICE = "vllm_colpali"
REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / "charts/cogniverse"


def profiles_served_by_colpali(config: dict) -> dict[str, str]:
    """``{profile: base schema}`` of the profiles ``config`` embeds with the
    ColPali service."""
    return {
        name: profile["schema_name"]
        for name, profile in config["backend"]["profiles"].items()
        if (profile.get("inference_services") or {}).get("embedding") == SERVICE
    }


_SHIPPED = profiles_served_by_colpali(
    json.loads((REPO_ROOT / "configs/config.json").read_text())
)
COLPALI_PROFILES = frozenset(_SHIPPED)
COLPALI_SCHEMAS = frozenset(_SHIPPED.values())


def service_enabled(service: str, values_files: Sequence[Path]) -> bool:
    """``inference.<service>.enabled`` after ``values_files`` in order, a later
    file overriding an earlier one as Helm layers them."""
    enabled = False
    for path in values_files:
        inference = (yaml.safe_load(path.read_text()) or {}).get("inference") or {}
        enabled = (inference.get(service) or {}).get("enabled", enabled)
    return enabled


def colpali_enabled(values_files: Sequence[Path]) -> bool:
    return service_enabled(SERVICE, values_files)


def host_values_files(chart: Path = CHART) -> list[Path]:
    """The values files a deploy from this host layers."""
    from cogniverse_cli.images import detect_torch_backend

    return [chart / "values.yaml", chart / f"values.{detect_torch_backend()}.yaml"]


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--colpali",
        action="store_true",
        help="Run the tests of the opt-in ColPali service",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", f"{MARKER}: tests of ColPali itself; collected where it is enabled"
    )


def pytest_collection_modifyitems(config, items) -> None:
    marked = [item for item in items if item.get_closest_marker(MARKER)]
    if (
        not marked
        or config.getoption("--colpali")
        or colpali_enabled(host_values_files())
    ):
        return
    config.hook.pytest_deselected(items=marked)
    items[:] = [item for item in items if item not in set(marked)]
