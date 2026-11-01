"""The adapter registry lives in core: agents and finetuning both read it there,
and importing it pulls in nothing beyond the standard library and core."""

from __future__ import annotations

import ast
import importlib.util

import pytest

from tests.utils.package_deps import LIBS, modules_importing

pytestmark = [pytest.mark.unit]

ADAPTERS = LIBS / "core" / "cogniverse_core" / "adapters"


def _module_level_import_roots(source) -> set[str]:
    roots: set[str] = set()
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_core_exports_the_adapter_registry_api() -> None:
    import cogniverse_core.adapters as adapters

    assert sorted(adapters.__all__) == [
        "AdapterInfo",
        "AdapterMetadata",
        "AdapterRegistry",
        "AdapterStorage",
        "HuggingFaceStorage",
        "LocalStorage",
        "download_adapter",
        "generate_adapter_id",
        "get_active_adapter_for_inference",
        "get_storage_backend",
        "list_available_adapters",
        "resolve_adapter_path",
        "upload_adapter",
    ]


def test_the_finetuning_registry_module_is_gone() -> None:
    assert importlib.util.find_spec("cogniverse_finetuning.registry") is None
    assert modules_importing("agents", "cogniverse_finetuning") == []
    assert modules_importing("finetuning", "cogniverse_finetuning.registry") == []


def test_adapter_modules_import_only_stdlib_and_core_at_module_level() -> None:
    assert {
        source.name: _module_level_import_roots(source)
        for source in sorted(ADAPTERS.glob("*.py"))
    } == {
        "__init__.py": {"cogniverse_core"},
        "adapter_registry.py": {
            "cogniverse_core",
            "datetime",
            "logging",
            "typing",
            "uuid",
        },
        "inference.py": {"dataclasses", "logging", "typing"},
        "models.py": {"dataclasses", "datetime", "json", "typing"},
        "storage.py": {
            "abc",
            "asyncio",
            "dataclasses",
            "logging",
            "os",
            "pathlib",
            "shutil",
            "tempfile",
            "typing",
            "urllib",
            "uuid",
        },
    }
