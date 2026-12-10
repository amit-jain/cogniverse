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

Third-party imports are held to the declared closure: every non-stdlib module
a package imports, module or function level, or names as a string passed to
``importlib.import_module`` (directly, or as a constant in the scope of a call
whose argument is computed), must be provided by a distribution in the
transitive closure of the package's ``dependencies``. An import inside
``try/except ImportError`` may instead be provided through an extra.
"""

from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Mapping
from functools import cache
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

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


_DOTTED = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*$")
_IMPORT_CALLS = {"import_module", "__import__"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)


@cache
def _installed_modules() -> Mapping[str, tuple[str, ...]]:
    return {
        top: tuple(sorted({canonicalize_name(dist) for dist in dists}))
        for top, dists in importlib.metadata.packages_distributions().items()
    }


@cache
def _dist_paths(dist: str) -> frozenset[str]:
    return frozenset(
        str(file) for file in importlib.metadata.distribution(dist).files or ()
    )


def providers(module: str) -> set[str]:
    """Installed distributions providing ``module``. A top-level name several
    distributions share (a namespace package) is narrowed to those holding
    the longest prefix of the dotted path."""
    candidates = set(_installed_modules().get(module.split(".")[0], ()))
    parts = module.split(".")
    for length in range(len(parts), 1, -1):
        prefix = "/".join(parts[:length])
        holding = {
            dist
            for dist in candidates
            if any(
                path.startswith(prefix + "/") or path == prefix + ".py"
                for path in _dist_paths(dist)
            )
        }
        if holding:
            return holding
    return candidates


def _import_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not node.args:
        return False
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name in _IMPORT_CALLS


def _scope(node: ast.AST, parents: dict[int, ast.AST]) -> ast.AST:
    current = node
    while not isinstance(current, _SCOPES):
        current = parents[id(current)]
    return current


def _third_party(name: str) -> bool:
    top = name.split(".")[0]
    return not top.startswith("cogniverse_") and top not in sys.stdlib_module_names


def third_party_imports(source: Path) -> dict[str, str]:
    """``{dotted module: REQUIRED | OPTIONAL}`` for every non-stdlib,
    non-workspace module ``source`` imports. A string constant counts when it
    is the argument of ``import_module``/``__import__``, or an installed
    module's dotted name in the scope of such a call whose argument is
    computed. A module imported both ways is REQUIRED."""
    tree = ast.parse(source.read_text(), filename=str(source))
    parents = {
        id(child): parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    found: dict[str, str] = {}

    def add(name: str, node: ast.AST) -> None:
        if not _third_party(name):
            return
        kind = OPTIONAL if _optional_import(node, parents) else REQUIRED
        if found.get(name) != REQUIRED:
            found[name] = kind

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name, node)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            add(node.module, node)
        elif _import_call(node):
            target = node.args[0]
            if isinstance(target, ast.Constant) and isinstance(target.value, str):
                if _DOTTED.match(target.value):
                    add(target.value, node)
                continue
            for const in ast.walk(_scope(node, parents)):
                if (
                    isinstance(const, ast.Constant)
                    and isinstance(const.value, str)
                    and _DOTTED.match(const.value)
                    and const.value.split(".")[0] in _installed_modules()
                ):
                    add(const.value, node)
    return found


def _requirements(
    dist: str, extras: frozenset[str], packages: dict[str, dict]
) -> list[Requirement]:
    if dist in packages:
        project = packages[dist]["project"]
        specs = list(project.get("dependencies", []))
        for extra in sorted(extras):
            specs.extend(project.get("optional-dependencies", {}).get(extra, []))
        return [Requirement(spec) for spec in specs]
    try:
        requires = importlib.metadata.requires(dist) or []
    except importlib.metadata.PackageNotFoundError:
        return []
    active = {""} | extras
    return [
        req
        for req in map(Requirement, requires)
        if req.marker is None or any(req.marker.evaluate({"extra": e}) for e in active)
    ]


def dependency_closure(
    requirements: list[Requirement], packages: dict[str, dict]
) -> set[str]:
    """Canonical names of ``requirements`` and everything they transitively
    require in this environment: workspace packages from their
    ``pyproject.toml``, the rest from installed metadata, extras followed."""
    seen: set[tuple[str, frozenset[str]]] = set()
    stack = [
        req
        for req in requirements
        if req.marker is None or req.marker.evaluate({"extra": ""})
    ]
    while stack:
        req = stack.pop()
        key = (canonicalize_name(req.name), frozenset(req.extras))
        if key in seen:
            continue
        seen.add(key)
        stack.extend(_requirements(key[0], key[1], packages))
    return {name for name, _ in seen}


def third_party_mismatches(libs: Path) -> list[tuple[str, str, str]]:
    """``(distribution, imported module, problem)`` for every third-party
    import no distribution in the package's declared closure provides."""
    packages: dict[str, dict] = {}
    for pyproject in sorted(libs.glob("*/pyproject.toml")):
        data = tomllib.loads(pyproject.read_text())
        packages[canonicalize_name(data["project"]["name"])] = {
            "root": pyproject.parent,
            "project": data["project"],
            "modules": data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"],
        }
    mismatches: set[tuple[str, str, str]] = set()
    for name, pkg in packages.items():
        project = pkg["project"]
        base = [Requirement(spec) for spec in project.get("dependencies", [])]
        extras = [
            Requirement(spec)
            for specs in project.get("optional-dependencies", {}).values()
            for spec in specs
        ]
        required = dependency_closure(base, packages)
        optional = dependency_closure(base + extras, packages)
        imports: dict[str, str] = {}
        for module in pkg["modules"]:
            for source in sorted((pkg["root"] / module).rglob("*.py")):
                for imported, kind in third_party_imports(source).items():
                    if imports.get(imported) != REQUIRED:
                        imports[imported] = kind
        for imported, kind in imports.items():
            dists = providers(imported)
            if not dists:
                problem = "no installed distribution provides it"
            elif kind == REQUIRED and not dists & required:
                problem = "imported, not in the dependencies closure"
            elif not dists & optional:
                problem = "optionally imported, not in any extra"
            else:
                continue
            mismatches.add((name, imported.split(".")[0], problem))
    return sorted(mismatches)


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
        """A pinned spec (``x==1``) is written as is; a bare name is the
        workspace package ``cogniverse-<name>``."""
        return ", ".join(
            f'"{dep}"' if "==" in dep else f'"cogniverse-{dep}"' for dep in names
        )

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


UNDECLARED_THIRD_PARTY = [
    ("cogniverse-cli", "fireredvad", "no installed distribution provides it"),
    ("cogniverse-cli", "gliclass", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "gliner", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "insightface", "no installed distribution provides it"),
    ("cogniverse-cli", "librosa", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "onnxruntime", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "peft", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "pylate", "imported, not in the dependencies closure"),
    ("cogniverse-cli", "silero_vad", "no installed distribution provides it"),
    ("cogniverse-cli", "torch", "imported, not in the dependencies closure"),
    ("cogniverse-core", "colpali_engine", "imported, not in the dependencies closure"),
    ("cogniverse-core", "faster_whisper", "optionally imported, not in any extra"),
    ("cogniverse-core", "gliner", "imported, not in the dependencies closure"),
    ("cogniverse-core", "librosa", "imported, not in the dependencies closure"),
    ("cogniverse-core", "modal", "imported, not in the dependencies closure"),
    ("cogniverse-core", "pylate", "optionally imported, not in any extra"),
    ("cogniverse-core", "torch", "imported, not in the dependencies closure"),
    ("cogniverse-runtime", "torch", "imported, not in the dependencies closure"),
]
"""Third-party imports no declaration covers: the cli's sidecar servers under
``modal_inference/servers`` (each runs in an image that installs its own
stack), the in-process model backends in core and runtime (the torch stack
behind ``require_in_process_backend``, an extra only in agents), and core's
Modal adapter storage. A row leaves this list when its package declares the
import, or guards it with ``except ImportError`` and an extra provides it."""


def test_third_party_detector_flags_every_undeclared_import_form(
    tmp_path: Path,
) -> None:
    libs = tmp_path / "libs"
    _package(
        libs,
        "alpha",
        ["requests==2.33.1", "dspy[optuna]==3.4.0"],
        {
            "declared.py": "import requests\nimport json, sys\n",
            "transitive.py": "def f():\n    import urllib3\n    return urllib3\n",
            "via_extra.py": "def f():\n    import optuna\n    return optuna\n",
            "hidden.py": "def f():\n    import xgboost\n    return xgboost\n",
            "from_hidden.py": "def f():\n    from PIL import Image\n    return Image\n",
            "dynamic.py": (
                "import importlib\n"
                "def load():\n"
                '    return importlib.import_module("tabulate")\n'
            ),
            "scoped.py": (
                "import importlib\n"
                "def load(kind):\n"
                '    name = {"pack": "msgpack", "label": "language"}[kind]\n'
                "    return importlib.import_module(name)\n"
            ),
            "prose.py": 'NOTE = "ijson"\n',
            "missing.py": "def f():\n    import not_an_installed_module_xyz\n",
            "swallowed.py": (
                "try:\n    import s3fs\nexcept Exception:\n    s3fs = None\n"
            ),
            "workspace.py": "def f():\n    import cogniverse_beta\n",
        },
    )

    assert third_party_mismatches(libs) == [
        ("cogniverse-alpha", "PIL", "imported, not in the dependencies closure"),
        ("cogniverse-alpha", "msgpack", "imported, not in the dependencies closure"),
        (
            "cogniverse-alpha",
            "not_an_installed_module_xyz",
            "no installed distribution provides it",
        ),
        ("cogniverse-alpha", "s3fs", "imported, not in the dependencies closure"),
        ("cogniverse-alpha", "tabulate", "imported, not in the dependencies closure"),
        ("cogniverse-alpha", "xgboost", "imported, not in the dependencies closure"),
    ]


def test_third_party_detector_follows_workspace_dependencies(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    uses = "def f():\n    import tabulate\n    return tabulate\n"
    _package(libs, "alpha", ["beta"], {"uses.py": uses})
    _package(libs, "beta", ["tabulate==0.10.0"], {})
    _package(libs, "gamma", ["delta"], {"uses.py": uses})
    _package(libs, "delta", [], {})

    assert third_party_mismatches(libs) == [
        ("cogniverse-gamma", "tabulate", "imported, not in the dependencies closure"),
    ]


def test_third_party_detector_requires_optional_imports_in_an_extra(
    tmp_path: Path,
) -> None:
    libs = tmp_path / "libs"
    guarded = "try:\n    import tabulate\nexcept ImportError:\n    tabulate = None\n"
    _package(
        libs, "alpha", [], {"opt.py": guarded}, extras={"fmt": ["tabulate==0.10.0"]}
    )
    _package(libs, "beta", ["tabulate==0.10.0"], {"opt.py": guarded})
    _package(libs, "gamma", [], {"opt.py": guarded})
    _package(
        libs,
        "delta",
        [],
        {"opt.py": guarded, "hard.py": "import tabulate\n"},
        extras={"fmt": ["tabulate==0.10.0"]},
    )

    assert third_party_mismatches(libs) == [
        ("cogniverse-delta", "tabulate", "imported, not in the dependencies closure"),
        ("cogniverse-gamma", "tabulate", "optionally imported, not in any extra"),
    ]


def test_providers_narrow_a_shared_namespace_to_its_owner() -> None:
    assert providers("opentelemetry.sdk.trace") == {"opentelemetry-sdk"}
    assert providers("google.protobuf") == {"protobuf"}
    assert providers("tree_sitter_python") == {"tree-sitter-python"}
    assert providers("yaml") == {"pyyaml"}
    assert providers("not_an_installed_module_xyz") == set()


def _mirror_libs(target: Path, mutate: dict[str, tuple[str, str]]) -> Path:
    """``libs/`` rebuilt under ``target``: sources symlinked, each
    ``pyproject.toml`` copied with ``mutate[pkg] = (old, new)`` applied."""
    libs = target / "libs"
    for pyproject in sorted(LIBS.glob("*/pyproject.toml")):
        pkg = pyproject.parent.name
        root = libs / pkg
        root.mkdir(parents=True)
        text = pyproject.read_text()
        if pkg in mutate:
            old, new = mutate[pkg]
            assert old in text, (pkg, old)
            text = text.replace(old, new)
        (root / "pyproject.toml").write_text(text)
        data = tomllib.loads(text)
        for module in data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]:
            (root / module).symlink_to(pyproject.parent / module)
    return libs


def test_tree_sitter_undeclared_in_agents_is_reported_for_agents_and_runtime(
    tmp_path: Path,
) -> None:
    tree_sitter = (
        '    "tree-sitter==0.25.2",\n'
        '    "tree-sitter-python==0.25.0",\n'
        '    "tree-sitter-javascript==0.25.0",\n'
        '    "tree-sitter-typescript==0.23.2",\n'
        '    "tree-sitter-go==0.25.0",\n'
    )
    libs = _mirror_libs(tmp_path, {"agents": (tree_sitter, "")})
    modules = (
        "tree_sitter",
        "tree_sitter_go",
        "tree_sitter_javascript",
        "tree_sitter_python",
        "tree_sitter_typescript",
    )
    undeclared = [
        (pkg, module, "imported, not in the dependencies closure")
        for pkg in ("cogniverse-agents", "cogniverse-runtime")
        for module in modules
    ]

    assert third_party_mismatches(libs) == sorted(UNDECLARED_THIRD_PARTY + undeclared)


def test_every_package_declares_the_third_party_modules_it_imports() -> None:
    assert third_party_mismatches(LIBS) == UNDECLARED_THIRD_PARTY
