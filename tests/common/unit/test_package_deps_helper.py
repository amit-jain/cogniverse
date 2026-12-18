"""The declared/imported dependency readers the per-package layering tests use."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.package_deps import (
    declared_firstparty_deps,
    imported_firstparty_packages,
    modules_importing,
    optional_firstparty_deps,
)

pytestmark = [pytest.mark.unit]


@pytest.fixture
def libs(tmp_path: Path) -> Path:
    package = tmp_path / "telemetry-alpha" / "cogniverse_telemetry_alpha"
    (package / "sub").mkdir(parents=True)
    (tmp_path / "telemetry-alpha" / "pyproject.toml").write_text(
        "[project]\n"
        'name = "cogniverse-telemetry-alpha"\n'
        "dependencies = [\n"
        '    "cogniverse-sdk",\n'
        '    "cogniverse-core[extra]>=0.1",\n'
        '    "pydantic==2.13.5",\n'
        "]\n"
        "[project.optional-dependencies]\n"
        'backend = ["cogniverse-vespa", "numpy==2.4.4"]\n'
        'plain = ["numpy==2.4.4"]\n'
    )
    (package / "__init__.py").write_text(
        "import os\nfrom cogniverse_telemetry_alpha.sub import x\n"
    )
    (package / "sub" / "__init__.py").write_text(
        "from cogniverse_core.registries import Registry\n"
        "\n"
        "def lazy():\n"
        "    import cogniverse_agents.profile\n"
        "    from cogniverse_vespa import thing\n"
        "    from . import sibling\n"
    )
    return tmp_path


def test_declared_deps_strip_extras_and_versions(libs: Path) -> None:
    assert declared_firstparty_deps("telemetry-alpha", libs) == {
        "cogniverse-sdk",
        "cogniverse-core",
    }


def test_optional_deps_list_only_extras_adding_a_cogniverse_package(
    libs: Path,
) -> None:
    assert optional_firstparty_deps("telemetry-alpha", libs) == {
        "backend": {"cogniverse-vespa"}
    }


def test_imports_cover_function_level_and_skip_the_own_package(libs: Path) -> None:
    assert imported_firstparty_packages("telemetry-alpha", libs) == {
        "cogniverse-core",
        "cogniverse-agents",
        "cogniverse-vespa",
    }


def test_modules_importing_names_each_site_under_the_prefix(libs: Path) -> None:
    assert modules_importing("telemetry-alpha", "cogniverse_agents", libs) == [
        "telemetry-alpha/cogniverse_telemetry_alpha/sub/__init__.py:4"
    ]
    assert modules_importing("telemetry-alpha", "cogniverse_core.registries", libs) == [
        "telemetry-alpha/cogniverse_telemetry_alpha/sub/__init__.py:1"
    ]
    assert modules_importing("telemetry-alpha", "cogniverse_core.reg", libs) == []
