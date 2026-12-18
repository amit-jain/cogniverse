"""Synthetic requires every workspace package it imports and none above it."""

from __future__ import annotations

import pytest

from tests.utils.package_deps import (
    declared_firstparty_deps,
    imported_firstparty_packages,
)

pytestmark = [pytest.mark.unit]

SYNTHETIC_DEPS = {
    "cogniverse-sdk",
    "cogniverse-foundation",
    "cogniverse-core",
    "cogniverse-vespa",
}


def test_synthetic_declares_its_workspace_dependencies() -> None:
    assert declared_firstparty_deps("synthetic") == SYNTHETIC_DEPS


def test_vespa_does_not_depend_back_on_synthetic() -> None:
    assert declared_firstparty_deps("vespa") == {
        "cogniverse-sdk",
        "cogniverse-foundation",
        "cogniverse-core",
    }
    assert "cogniverse-synthetic" not in imported_firstparty_packages("vespa")


def test_synthetic_imports_exactly_what_it_declares() -> None:
    assert imported_firstparty_packages("synthetic") == SYNTHETIC_DEPS
