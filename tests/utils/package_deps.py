"""Declared and imported first-party dependencies of a workspace package."""

from __future__ import annotations

import ast
import tomllib
from collections.abc import Iterator
from pathlib import Path

LIBS = Path(__file__).resolve().parents[2] / "libs"


def _requirement_name(requirement: str) -> str:
    for separator in ("[", "=", ">", "<", "~", "!", ";", " "):
        requirement = requirement.split(separator)[0]
    return requirement.strip()


def _project(lib: str, libs: Path) -> dict:
    return tomllib.loads((libs / lib / "pyproject.toml").read_text())["project"]


def declared_firstparty_deps(lib: str, libs: Path = LIBS) -> set[str]:
    """Distribution names of the cogniverse packages ``libs/<lib>`` requires."""
    return {
        _requirement_name(requirement)
        for requirement in _project(lib, libs).get("dependencies", [])
        if requirement.startswith("cogniverse-")
    }


def optional_firstparty_deps(lib: str, libs: Path = LIBS) -> dict[str, set[str]]:
    """Per extra, the cogniverse distributions it adds; extras adding none are omitted."""
    extras: dict[str, set[str]] = {}
    for extra, requirements in (
        _project(lib, libs).get("optional-dependencies", {}).items()
    ):
        names = {
            _requirement_name(requirement)
            for requirement in requirements
            if requirement.startswith("cogniverse-")
        }
        if names:
            extras[extra] = names
    return extras


def _imports(lib: str, libs: Path) -> Iterator[tuple[str, int, str]]:
    """(path relative to libs/, line, imported module) for every absolute
    import in ``libs/<lib>``, module or function level."""
    own = "cogniverse_" + lib.replace("-", "_")
    for source in sorted((libs / lib / own).rglob("*.py")):
        relative = str(source.relative_to(libs))
        for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield relative, node.lineno, alias.name
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                yield relative, node.lineno, node.module


def imported_firstparty_packages(lib: str, libs: Path = LIBS) -> set[str]:
    """Distribution names of the other cogniverse packages ``libs/<lib>`` imports."""
    own = "cogniverse_" + lib.replace("-", "_")
    return {
        module.split(".")[0].replace("_", "-")
        for _, _, module in _imports(lib, libs)
        if module.startswith("cogniverse_") and module.split(".")[0] != own
    }


def modules_importing(lib: str, module_prefix: str, libs: Path = LIBS) -> list[str]:
    """``path:line`` of every import in ``libs/<lib>`` of ``module_prefix`` or below."""
    return [
        f"{path}:{line}"
        for path, line, module in _imports(lib, libs)
        if module == module_prefix or module.startswith(module_prefix + ".")
    ]
