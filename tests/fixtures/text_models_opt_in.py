"""Collect the tests of DenseOn, LateOn and LateOn-Code where each is enabled.

The three are opt-in services. A test that needs one runs when the chart values
this host deploys with turn it on (``inference.<service>.enabled``), or when
the session names it with ``--text-model <service>``. Otherwise the test is
deselected.

A test needs the services it names with ``requires_inference`` and those its
fixtures resolve (``FIXTURE_SERVICES``).
"""

from __future__ import annotations

from tests.fixtures.chart_models import OPT_IN_TEXT_MODELS
from tests.fixtures.colpali_opt_in import host_values_files, service_enabled

FIXTURE_SERVICES = {
    "pylate_server": "colbert_pylate",
    "served_code_colbert": "code_colbert_pylate",
}


def needed_text_models(item) -> set[str]:
    """The opt-in text services ``item`` cannot run without."""
    named = {
        marker.args[0]
        for marker in item.iter_markers("requires_inference")
        if marker.args
    }
    resolved = {
        FIXTURE_SERVICES[fixture]
        for fixture in getattr(item, "fixturenames", ())
        if fixture in FIXTURE_SERVICES
    }
    return (named | resolved) & set(OPT_IN_TEXT_MODELS)


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--text-model",
        action="append",
        default=[],
        choices=OPT_IN_TEXT_MODELS,
        help="Run the tests of this opt-in text service; repeatable",
    )


def pytest_collection_modifyitems(config, items) -> None:
    needed = {item: needed_text_models(item) for item in items}
    if not any(needed.values()):
        return
    values_files = host_values_files()
    enabled = set(config.getoption("--text-model")) | {
        service
        for service in OPT_IN_TEXT_MODELS
        if service_enabled(service, values_files)
    }
    off = [item for item in items if needed[item] - enabled]
    if off:
        config.hook.pytest_deselected(items=off)
        items[:] = [item for item in items if not needed[item] - enabled]
