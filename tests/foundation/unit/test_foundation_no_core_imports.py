"""Foundation must not import upward into cogniverse_core.

Foundation is a lower layer than core (core depends on foundation). Foundation
code that reaches back into ``cogniverse_core`` — e.g. config/manager.py's
top-level ``from cogniverse_core.common.tenant_utils import ...`` — forms a
dependency cycle: importing ``cogniverse_foundation.config.manager`` pulled in
core at import time. The shared pure helpers (tenant identity, DSPy registries)
now live in ``cogniverse_foundation.common``; core re-exports them. This test
scans every foundation source file and fails if any reintroduces a core import.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

FOUNDATION_SRC = (
    Path(__file__).resolve().parents[3]
    / "libs"
    / "foundation"
    / "cogniverse_foundation"
)

pytestmark = [pytest.mark.unit]


def _foundation_files():
    return sorted(FOUNDATION_SRC.rglob("*.py"))


def test_no_foundation_module_imports_cogniverse_core():
    offenders = []
    for path in _foundation_files():
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped.startswith(("import cogniverse_core", "from cogniverse_core")):
                rel = path.relative_to(FOUNDATION_SRC.parents[1])
                offenders.append(f"{rel}:{lineno}: {stripped}")
    assert not offenders, "foundation must not import cogniverse_core:\n" + "\n".join(
        offenders
    )


def test_core_reexports_foundation_tenant_utils():
    import cogniverse_core.common.tenant_utils as ct
    import cogniverse_foundation.common.tenant_utils as ft

    for name in (
        "require_tenant_id",
        "canonical_tenant_id",
        "parse_tenant_id",
        "validate_tenant_id",
        "get_tenant_storage_path",
        "sanitize_k8s_label_value",
    ):
        assert getattr(ct, name) is getattr(ft, name)
    assert ct.SYSTEM_TENANT_ID == ft.SYSTEM_TENANT_ID == "__system__"
    # The tenant-existence check reads the runtime's tenant registry, so it
    # lives in the runtime; core keeps the deletion markers.
    assert ct.__all__ == [
        "SYSTEM_TENANT_ID",
        "TEST_TENANT_ID",
        "parse_tenant_id",
        "canonical_tenant_id",
        "get_tenant_storage_path",
        "validate_tenant_id",
        "require_tenant_id",
        "sanitize_k8s_label_value",
        "TenantDeletedError",
        "mark_tenant_deleted",
        "complete_tenant_delete",
        "clear_tenant_deleted",
        "tenant_is_deleted",
        "tenant_delete_pending",
        "raise_if_tenant_deleted",
    ]
    assert (
        hasattr(ct, "assert_tenant_exists"),
        hasattr(ct, "_TENANT_EXISTS_CACHE"),
    ) == (
        False,
        False,
    )


def test_core_reexports_foundation_dspy_registry():
    import cogniverse_core.common.dspy_module_registry as cdr
    import cogniverse_foundation.common.dspy_module_registry as fdr

    assert cdr.DSPyModuleRegistry is fdr.DSPyModuleRegistry
    assert cdr.DSPyOptimizerRegistry is fdr.DSPyOptimizerRegistry


_SAME_OR_LOWER_LAYER = ("cogniverse_foundation", "cogniverse_sdk")


def _upward_imports(package_root: Path) -> list[str]:
    """Every import of a ``cogniverse_*`` package other than foundation or the
    SDK under ``package_root``, at module or function level, as
    ``path:line: module``."""
    offenders = []
    for path in sorted(package_root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top.startswith("cogniverse_") and top not in _SAME_OR_LOWER_LAYER:
                    rel = path.relative_to(package_root.parent).as_posix()
                    offenders.append(f"{rel}:{node.lineno}: {name}")
    return offenders


def test_detector_reports_module_and_function_level_upward_imports(tmp_path):
    package = tmp_path / "cogniverse_foundation"
    (package / "config").mkdir(parents=True)
    (package / "config" / "utils.py").write_text(
        "import json\n"
        "from cogniverse_sdk.interfaces.config_store import ConfigStore\n"
        "\n"
        "def build():\n"
        "    from cogniverse_vespa.config.config_store import VespaConfigStore\n"
        "    import cogniverse_agents.search\n"
    )
    (package / "same_layer.py").write_text("from cogniverse_foundation.a import b\n")

    assert _upward_imports(package) == [
        "cogniverse_foundation/config/utils.py:5: cogniverse_vespa.config.config_store",
        "cogniverse_foundation/config/utils.py:6: cogniverse_agents.search",
    ]


def test_no_foundation_module_imports_a_package_above_it():
    assert _upward_imports(FOUNDATION_SRC) == []
