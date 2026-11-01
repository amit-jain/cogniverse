"""Each workspace package declares exactly the workspace packages it imports.

``uv sync`` installs the whole workspace into one environment, so an import
of a package that is not declared runs green here and fails in an
environment holding only the package and its declared dependencies. Every
module is walked with ``ast``: module-level and function-level imports,
imports under ``if TYPE_CHECKING``, and string-named dynamic imports (a
string constant that is a dotted ``cogniverse_*`` module path, optionally
``:attribute``, as passed to ``importlib.import_module`` or written as an
entry-point or class path). An import inside ``try/except ImportError`` is
optional: its package must be declared in ``dependencies`` or in an
optional-dependency extra. Every other import's package must be in
``dependencies``, and every package in ``dependencies`` must be imported.
The declared graph, extras included, must be acyclic.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LIBS = REPO_ROOT / "libs"

_MODULE_PATH = re.compile(
    r"^(cogniverse_[a-z0-9_]+)(\.[A-Za-z_]\w*)*(:[A-Za-z_][\w.]*)?$"
)
_OPTIONAL_HANDLERS = {"ImportError", "ModuleNotFoundError"}
REQUIRED = "required"
OPTIONAL = "optional"


def _requirement_name(requirement: str) -> str:
    for stop in "[=<>!~; ":
        requirement = requirement.split(stop, 1)[0]
    return requirement.strip()


def _workspace_names(requirements: list[str]) -> set[str]:
    return {
        _requirement_name(req) for req in requirements if req.startswith("cogniverse")
    }


def workspace_packages(libs: Path) -> dict[str, dict]:
    """``{distribution: {"root", "modules", "declared", "extras"}}``."""
    packages: dict[str, dict] = {}
    for pyproject in sorted(libs.glob("*/pyproject.toml")):
        data = tomllib.loads(pyproject.read_text())
        project = data["project"]
        packages[project["name"]] = {
            "root": pyproject.parent,
            "modules": data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"],
            "declared": _workspace_names(project.get("dependencies", [])),
            "extras": set().union(
                *(
                    _workspace_names(reqs)
                    for reqs in project.get("optional-dependencies", {}).values()
                )
            ),
        }
    return packages


def _optional_import(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    current = node
    while id(current) in parents:
        current = parents[id(current)]
        if isinstance(current, ast.Try) and any(
            handler.type is not None
            and set(re.findall(r"[A-Za-z_]+", ast.unparse(handler.type)))
            & _OPTIONAL_HANDLERS
            for handler in current.handlers
        ):
            return True
    return False


def _imports(source: Path) -> list[tuple[str, str, bool]]:
    """``(name, kind, string_named)`` for every cogniverse import in
    ``source``; ``name`` is the dotted module (or ``module:attribute``)."""
    tree = ast.parse(source.read_text(), filename=str(source))
    parents = {
        id(child): parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    found: list[tuple[str, str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value] if _MODULE_PATH.match(node.value) else []
        else:
            continue
        kind = OPTIONAL if _optional_import(node, parents) else REQUIRED
        string_named = isinstance(node, ast.Constant)
        found.extend(
            (name, kind, string_named)
            for name in names
            if name.startswith("cogniverse_")
        )
    return found


def imported_packages(source: Path) -> dict[str, str]:
    """``{top-level cogniverse module: REQUIRED | OPTIONAL}`` for ``source``.

    A module imported both ways is REQUIRED.
    """
    found: dict[str, str] = {}
    for name, kind, _ in _imports(source):
        top = name.split(".")[0].split(":")[0]
        if found.get(top) != REQUIRED:
            found[top] = kind
    return found


def string_named_targets(source: Path) -> set[str]:
    """The string-named imports in ``source`` outside ``try/except
    ImportError``, as written (``module`` or ``module:attribute``)."""
    return {
        name
        for name, kind, string_named in _imports(source)
        if string_named and kind == REQUIRED
    }


def declaration_mismatches(libs: Path) -> list[tuple[str, str, str]]:
    """``(distribution, workspace package, problem)`` for every import not
    declared as its kind requires and every declared package never imported."""
    packages = workspace_packages(libs)
    owner = {
        module: name for name, pkg in packages.items() for module in pkg["modules"]
    }
    mismatches: list[tuple[str, str, str]] = []
    for name, pkg in packages.items():
        imports: dict[str, set[str]] = defaultdict(set)
        for module in pkg["modules"]:
            for source in sorted((pkg["root"] / module).rglob("*.py")):
                for top, kind in imported_packages(source).items():
                    target = owner.get(top)
                    if target not in (None, name):
                        imports[target].add(kind)
        for target, kinds in sorted(imports.items()):
            if REQUIRED in kinds and target not in pkg["declared"]:
                mismatches.append((name, target, "imported, not in dependencies"))
            elif target not in pkg["declared"] | pkg["extras"]:
                mismatches.append((name, target, "optionally imported, not declared"))
        for target in sorted(pkg["declared"] - set(imports)):
            mismatches.append((name, target, "in dependencies, never imported"))
    return mismatches


def declared_cycles(libs: Path) -> list[list[str]]:
    """Every cycle in the declared dependency graph (dependencies and
    extras), each starting at its alphabetically first member."""
    graph = {
        name: sorted(pkg["declared"] | pkg["extras"])
        for name, pkg in workspace_packages(libs).items()
    }
    cycles: set[tuple[str, ...]] = set()

    def visit(node: str, path: list[str]) -> None:
        for dep in graph.get(node, []):
            if dep in path:
                cycle = path[path.index(dep) :]
                start = cycle.index(min(cycle))
                cycles.add(tuple(cycle[start:] + cycle[:start]))
            else:
                visit(dep, path + [dep])

    for node in graph:
        visit(node, [node])
    return [list(cycle) for cycle in sorted(cycles)]


def _package(
    libs: Path,
    name: str,
    deps: list[str],
    files: dict[str, str],
    extras: dict[str, list[str]] | None = None,
) -> None:
    root = libs / name
    module = f"cogniverse_{name}"
    (root / module).mkdir(parents=True)
    (root / module / "__init__.py").write_text("")
    for filename, source in files.items():
        (root / module / filename).write_text(source)

    def requirements(names: list[str]) -> str:
        return ", ".join(f'"cogniverse-{dep}"' for dep in names)

    dependencies = requirements(deps)
    optional = "".join(
        f"{extra} = [{requirements(extra_deps)}]\n"
        for extra, extra_deps in (extras or {}).items()
    )
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "cogniverse-{name}"\ndependencies = [{dependencies}]\n\n'
        f"[project.optional-dependencies]\n{optional}\n"
        f'[tool.hatch.build.targets.wheel]\npackages = ["{module}"]\n'
    )


def test_detector_flags_every_undeclared_import_form(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    _package(
        libs,
        "alpha",
        ["beta"],
        {
            "declared.py": "from cogniverse_beta import thing\n",
            "hidden.py": "def f():\n    from cogniverse_gamma.x import y\n    return y\n",
            "typed.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from cogniverse_delta import T\n"
            ),
            "dynamic.py": (
                "import importlib\n"
                "def load():\n"
                '    return importlib.import_module("cogniverse_epsilon.strategies")\n'
            ),
            "class_path.py": 'TARGET = "cogniverse_zeta.agent:Agent"\n',
            "prose.py": 'NOTE = "cogniverse_eta is a package name in a sentence"\n',
            "swallowed.py": (
                "try:\n    import cogniverse_theta\nexcept Exception:\n"
                "    cogniverse_theta = None\n"
            ),
        },
    )
    for name in ("beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"):
        _package(libs, name, [], {})

    assert declaration_mismatches(libs) == [
        ("cogniverse-alpha", "cogniverse-delta", "imported, not in dependencies"),
        ("cogniverse-alpha", "cogniverse-epsilon", "imported, not in dependencies"),
        ("cogniverse-alpha", "cogniverse-gamma", "imported, not in dependencies"),
        ("cogniverse-alpha", "cogniverse-theta", "imported, not in dependencies"),
        ("cogniverse-alpha", "cogniverse-zeta", "imported, not in dependencies"),
    ]
    assert declared_cycles(libs) == []


def test_string_named_targets_are_module_paths_outside_import_guards(
    tmp_path: Path,
) -> None:
    source = tmp_path / "module.py"
    source.write_text(
        "import importlib\n"
        "import cogniverse_v\n"
        'CLASS_PATH = "cogniverse_x.agents:SearchAgent"\n'
        "def load():\n"
        '    return importlib.import_module("cogniverse_y.strategies")\n'
        'PROSE = "cogniverse_z names a package"\n'
        "try:\n"
        '    importlib.import_module("cogniverse_w.optional")\n'
        "except ImportError:\n"
        "    pass\n"
    )

    assert string_named_targets(source) == {
        "cogniverse_x.agents:SearchAgent",
        "cogniverse_y.strategies",
    }


def test_detector_requires_optional_imports_in_an_extra(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    guarded = (
        "try:\n    import cogniverse_{dep}\nexcept ImportError:\n"
        "    cogniverse_{dep} = None\n"
    )
    _package(
        libs,
        "alpha",
        [],
        {"opt.py": guarded.format(dep="beta")},
        extras={"beta": ["beta"]},
    )
    _package(libs, "gamma", [], {"opt.py": guarded.format(dep="beta")})
    _package(libs, "beta", [], {})

    assert declaration_mismatches(libs) == [
        ("cogniverse-gamma", "cogniverse-beta", "optionally imported, not declared"),
    ]


def test_detector_flags_a_declared_package_never_imported(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    _package(libs, "alpha", ["beta", "gamma"], {"uses.py": "import cogniverse_beta\n"})
    _package(libs, "beta", [], {})
    _package(libs, "gamma", [], {})

    assert declaration_mismatches(libs) == [
        ("cogniverse-alpha", "cogniverse-gamma", "in dependencies, never imported"),
    ]


def test_detector_flags_packages_that_declare_each_other(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    _package(libs, "alpha", ["beta"], {})
    _package(libs, "beta", ["gamma"], {})
    _package(libs, "gamma", ["alpha"], {})
    _package(libs, "delta", [], {}, extras={"loop": ["epsilon"]})
    _package(libs, "epsilon", ["delta"], {})

    assert declared_cycles(libs) == [
        ["cogniverse-alpha", "cogniverse-beta", "cogniverse-gamma"],
        ["cogniverse-delta", "cogniverse-epsilon"],
    ]


def test_every_package_declares_exactly_what_it_imports() -> None:
    assert declaration_mismatches(LIBS) == []


def test_declared_workspace_graph_is_acyclic() -> None:
    assert declared_cycles(LIBS) == []
