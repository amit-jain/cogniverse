"""Each workspace package imports in an environment holding only it and its
declared dependencies.

``uv sync`` installs the whole workspace into one environment, where an
undeclared import — workspace or third-party — resolves anyway. Here each
package gets a fresh virtualenv with exactly the lockfile's closure for that
package (``uv export --package``: workspace packages built from ``libs/``,
third-party pinned by ``uv.lock``), and every module in its source tree is
imported, and every string-named import its source makes outside
``try/except ImportError`` resolved, in an isolated interpreter whose
working directory is outside the repository.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tests.common.unit.test_declared_package_graph import string_named_targets

pytestmark = pytest.mark.isolated_install

REPO_ROOT = Path(__file__).resolve().parents[3]
LIBS = REPO_ROOT / "libs"

_IMPORT_EVERY_MODULE = """
import importlib, importlib.metadata, json, re, sys
request = json.loads(sys.argv[1])
failures = {}
for name in request["modules"]:
    try:
        importlib.import_module(name)
    except BaseException as exc:
        failures[name] = f"{type(exc).__name__}: {exc}"

def resolve(target):
    module, _, attribute = target.partition(":")
    try:
        found = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if attribute or exc.name != module or "." not in module:
            raise
        module, _, attribute = module.rpartition(".")
        found = importlib.import_module(module)
    for part in attribute.split(".") if attribute else []:
        found = getattr(found, part)

for target in request["targets"]:
    try:
        resolve(target)
    except BaseException as exc:
        failures[target] = f"{type(exc).__name__}: {exc}"
names = {
    re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
    for dist in importlib.metadata.distributions()
}
installed = sorted(name for name in names if name.startswith("cogniverse-"))
print(json.dumps({"failures": failures, "installed": installed}))
"""


def _pyproject(package_dir: Path) -> dict:
    return tomllib.loads((package_dir / "pyproject.toml").read_text())


def _workspace() -> dict[str, Path]:
    return {
        _pyproject(path.parent)["project"]["name"]: path.parent
        for path in sorted(LIBS.glob("*/pyproject.toml"))
    }


def _declared_closure(dist: str, workspace: dict[str, Path]) -> list[str]:
    """``dist`` plus every workspace package it declares, transitively."""
    seen: set[str] = set()
    pending = [dist]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for requirement in _pyproject(workspace[name])["project"]["dependencies"]:
            dep = requirement.split("[")[0].split("=")[0].strip()
            if dep in workspace:
                pending.append(dep)
    return sorted(seen)


def _source_modules(package_dir: Path) -> list[str]:
    modules = []
    for top in _pyproject(package_dir)["tool"]["hatch"]["build"]["targets"]["wheel"][
        "packages"
    ]:
        for source in sorted((package_dir / top).rglob("*.py")):
            parts = source.relative_to(package_dir).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules.append(".".join(parts))
    return modules


def _wheel_modules(package_dir: Path) -> list[str]:
    return _pyproject(package_dir)["tool"]["hatch"]["build"]["targets"]["wheel"][
        "packages"
    ]


def _string_named_targets(package_dir: Path, workspace: dict[str, Path]) -> list[str]:
    """String-named imports of workspace modules in ``package_dir``'s source;
    other ``cogniverse_*`` strings (context-variable names) are not imports."""
    workspace_modules = {
        module for path in workspace.values() for module in _wheel_modules(path)
    }
    targets: set[str] = set()
    for top in _wheel_modules(package_dir):
        for source in (package_dir / top).rglob("*.py"):
            targets |= string_named_targets(source)
    return sorted(
        target
        for target in targets
        if target.split(":")[0].split(".")[0] in workspace_modules
    )


def _run(argv: list[str], cwd: Path) -> None:
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(
            f"{' '.join(argv)} exited {result.returncode}:\n{result.stderr}"
        )


@pytest.mark.parametrize("dist", sorted(_workspace()))
def test_package_imports_with_only_its_declared_dependencies(
    dist: str, tmp_path: Path
) -> None:
    workspace = _workspace()
    requirements = tmp_path / "requirements.txt"
    _run(
        [
            "uv",
            "export",
            "--package",
            dist,
            "--frozen",
            "--no-dev",
            "--no-hashes",
            "--no-header",
            "--no-annotate",
            "--no-editable",
            "--output-file",
            str(requirements),
        ],
        REPO_ROOT,
    )
    venv = tmp_path / "venv"
    _run(["uv", "venv", "--quiet", "--python", sys.executable, str(venv)], tmp_path)
    python = venv / "bin" / "python"
    _run(
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--python",
            str(python),
            "--no-deps",
            "--requirement",
            str(requirements),
        ],
        REPO_ROOT,
    )

    request = {
        "modules": _source_modules(workspace[dist]),
        "targets": _string_named_targets(workspace[dist], workspace),
    }
    result = subprocess.run(
        [str(python), "-I", "-c", _IMPORT_EVERY_MODULE, json.dumps(request)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])

    assert report["installed"] == _declared_closure(dist, workspace)
    assert report["failures"] == {}


def test_import_script_reports_each_unresolvable_target(tmp_path: Path) -> None:
    """The in-venv script names a missing module, a missing attribute and a
    missing dotted attribute, and resolves the ones that exist."""
    request = {
        "modules": ["cogniverse_sdk", "cogniverse_sdk.no_such_module"],
        "targets": [
            "cogniverse_sdk.document:Document",
            "cogniverse_sdk.document:NoSuchClass",
            "cogniverse_sdk.document.ContentType",
            "cogniverse_sdk.document.NoSuchName",
            "cogniverse_sdk.no_such_module:Thing",
        ],
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", _IMPORT_EVERY_MODULE, json.dumps(request)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    assert json.loads(result.stdout.strip().splitlines()[-1])["failures"] == {
        "cogniverse_sdk.no_such_module": (
            "ModuleNotFoundError: No module named 'cogniverse_sdk.no_such_module'"
        ),
        "cogniverse_sdk.document:NoSuchClass": (
            "AttributeError: module 'cogniverse_sdk.document' has no attribute "
            "'NoSuchClass'"
        ),
        "cogniverse_sdk.document.NoSuchName": (
            "AttributeError: module 'cogniverse_sdk.document' has no attribute "
            "'NoSuchName'"
        ),
        "cogniverse_sdk.no_such_module:Thing": (
            "ModuleNotFoundError: No module named 'cogniverse_sdk.no_such_module'"
        ),
    }
