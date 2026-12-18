"""The CLI requires the workspace packages it imports.

``cogniverse index`` extracts a file's knowledge graph in the CLI process with
cogniverse_agents' code and document extractors and posts the result to the
runtime's /graph/upsert.
"""

from __future__ import annotations

import pytest

from tests.utils.package_deps import (
    declared_firstparty_deps,
    imported_firstparty_packages,
)

pytestmark = [pytest.mark.unit]

CLI_DEPS = {"cogniverse-foundation", "cogniverse-agents"}


def test_cli_declares_exactly_the_packages_it_imports() -> None:
    assert declared_firstparty_deps("cli") == CLI_DEPS
    assert imported_firstparty_packages("cli") == CLI_DEPS


def test_agents_does_not_depend_back_on_the_cli() -> None:
    assert "cogniverse-cli" not in declared_firstparty_deps("agents")
    assert "cogniverse-cli" not in imported_firstparty_packages("agents")
