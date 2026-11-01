"""Finetuning sits above agents; agents never imports finetuning back."""

from __future__ import annotations

import pytest

from tests.utils.package_deps import (
    declared_firstparty_deps,
    imported_firstparty_packages,
)

pytestmark = [pytest.mark.unit]


def test_finetuning_declares_the_packages_below_it() -> None:
    assert declared_firstparty_deps("finetuning") == {
        "cogniverse-sdk",
        "cogniverse-foundation",
        "cogniverse-core",
        "cogniverse-synthetic",
        "cogniverse-agents",
    }
    assert imported_firstparty_packages("finetuning") == {
        "cogniverse-foundation",
        "cogniverse-core",
        "cogniverse-synthetic",
        "cogniverse-agents",
    }


def test_agents_does_not_import_finetuning() -> None:
    assert "cogniverse-finetuning" not in imported_firstparty_packages("agents")
    assert "cogniverse-agents" not in declared_firstparty_deps("core")
