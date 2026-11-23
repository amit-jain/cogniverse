"""The runtime requires every workspace package it imports."""

from __future__ import annotations

import pytest

from tests.utils.package_deps import (
    declared_firstparty_deps,
    imported_firstparty_packages,
    optional_firstparty_deps,
)

pytestmark = [pytest.mark.unit]

RUNTIME_DEPS = {
    "cogniverse-sdk",
    "cogniverse-foundation",
    "cogniverse-core",
    "cogniverse-synthetic",
    "cogniverse-vespa",
    "cogniverse-agents",
    "cogniverse-telemetry-phoenix",
    "cogniverse-evaluation",
}
# Imported only by router adapter training, behind the finetuning extra.
RUNTIME_EXTRA_DEPS = {"cogniverse-finetuning"}


def test_runtime_declares_exactly_the_packages_it_imports() -> None:
    assert declared_firstparty_deps("runtime") == RUNTIME_DEPS
    assert imported_firstparty_packages("runtime") == RUNTIME_DEPS | RUNTIME_EXTRA_DEPS


def test_vespa_is_not_offered_as_an_extra() -> None:
    assert optional_firstparty_deps("runtime") == {
        "all": {"cogniverse-agents"},
        "agents": {"cogniverse-agents"},
        "torch-local": {"cogniverse-agents"},
        "finetuning": {"cogniverse-finetuning"},
    }
