"""The runtime registers every ingestion strategy class it builds under the
``cogniverse.ingestion.strategies`` entry-point group core resolves them
through, and each shipped profile names a registered one."""

import inspect
import json
from pathlib import Path

import pytest

from cogniverse_core.registries.ingestion_strategy_registry import (
    IngestionStrategyRegistry,
)
from cogniverse_runtime.ingestion import strategies
from cogniverse_runtime.ingestion.processor_base import BaseStrategy

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]


def _defined_strategy_classes() -> dict[str, type]:
    return {
        name: cls
        for name, cls in inspect.getmembers(strategies, inspect.isclass)
        if issubclass(cls, BaseStrategy)
        and cls is not BaseStrategy
        and cls.__module__ == strategies.__name__
    }


def test_registered_classes_are_exactly_the_runtime_strategies():
    defined = _defined_strategy_classes()

    assert sorted(IngestionStrategyRegistry.list_available()) == sorted(defined)
    for name, cls in defined.items():
        assert IngestionStrategyRegistry.plugin_class(name) is cls


def test_every_shipped_profile_names_a_registered_strategy():
    config = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    named = {
        (profile_name, kind, strategy["class"])
        for profile_name, profile in config["backend"]["profiles"].items()
        for kind, strategy in profile.get("strategies", {}).items()
    }
    registered = set(IngestionStrategyRegistry.list_available())

    assert {entry for entry in named if entry[2] not in registered} == set()
    assert len(named) == 56


def test_unknown_class_raises_naming_the_registered_ones():
    with pytest.raises(ValueError) as raised:
        IngestionStrategyRegistry.plugin_class("NonexistentStrategy")

    assert str(raised.value) == (
        "Ingestion Strategy 'NonexistentStrategy' not found. "
        f"Available: {IngestionStrategyRegistry.list_available()}"
    )


def test_concurrent_cold_discovery_registers_each_class_once():
    import threading

    IngestionStrategyRegistry.reset()
    barrier = threading.Barrier(8)
    results: list[list[str]] = []
    errors: list[BaseException] = []

    def discover():
        barrier.wait()
        try:
            results.append(sorted(IngestionStrategyRegistry.list_available()))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=discover) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert results == [sorted(_defined_strategy_classes())] * 8
