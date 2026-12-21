"""Collect tests marked ``colpali`` only where ColPali is enabled.

ColPali is an opt-in service. Its own tests run when the chart values this
host deploys with turn it on (``inference.vllm_colpali.enabled`` in
``values.yaml`` or the device's overlay), or when the session asks for them
with ``--colpali``. Otherwise they are deselected.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml

MARKER = "colpali"
CHART = Path(__file__).resolve().parents[2] / "charts/cogniverse"


def colpali_enabled(values_files: Sequence[Path]) -> bool:
    """``inference.vllm_colpali.enabled`` after ``values_files`` in order, a
    later file overriding an earlier one as Helm layers them."""
    enabled = False
    for path in values_files:
        inference = (yaml.safe_load(path.read_text()) or {}).get("inference") or {}
        service = inference.get("vllm_colpali") or {}
        enabled = service.get("enabled", enabled)
    return enabled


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
