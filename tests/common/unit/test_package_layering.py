"""Every package an image installs imports only packages that image installs.

A package that imports a sibling outside its image's install set runs green
in the monorepo venv and fails at import inside the image; the runtime image
is built from the packages its Dockerfile copies and never ships
cogniverse-cli. Imports wrapped in ``try/except ImportError`` or under ``if TYPE_CHECKING``
are not executed in the image and are not counted.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LIBS = REPO_ROOT / "libs"
_OPTIONAL_HANDLERS = {"ImportError", "ModuleNotFoundError", "Exception"}
# Packages an image may lack by contract: the import site documents that it
# raises ImportError and every caller handles that as feature-absent.
OPTIONAL_PACKAGES: set[str] = set()


def image_packages(dockerfile: Path) -> list[str]:
    """Import names of the workspace packages a Dockerfile copies in."""
    return [
        f"cogniverse_{name.replace('-', '_')}"
        for name in re.findall(r"^COPY libs/([a-z-]+) ", dockerfile.read_text(), re.M)
    ]


def _guarded_by_import_error(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    current = node
    while id(current) in parents:
        current = parents[id(current)]
        if isinstance(current, ast.If) and "TYPE_CHECKING" in ast.unparse(current.test):
            return True
        if isinstance(current, ast.Try) and any(
            handler.type is None
            or any(
                name in _OPTIONAL_HANDLERS
                for name in re.findall(r"[A-Za-z_]+", ast.unparse(handler.type))
            )
            for handler in current.handlers
        ):
            return True
    return False


def required_cogniverse_imports(source: Path) -> set[str]:
    """Top-level cogniverse packages ``source`` imports unconditionally."""
    tree = ast.parse(source.read_text(), filename=str(source))
    parents = {
        id(child): parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        if _guarded_by_import_error(node, parents):
            continue
        found.update(n.split(".")[0] for n in names if n.startswith("cogniverse_"))
    return found


def image_import_violations(libs: Path, dockerfile: Path) -> list[tuple[str, str]]:
    """(file, imported_package) for every unconditional import the image lacks."""
    installed = image_packages(dockerfile)
    violations: list[tuple[str, str]] = []
    for package in installed:
        source_dir = next(libs.glob(f"*/{package}"))
        for py in sorted(source_dir.rglob("*.py")):
            for imported in sorted(required_cogniverse_imports(py)):
                if imported not in installed and imported not in OPTIONAL_PACKAGES:
                    violations.append((str(py.relative_to(libs)), imported))
    return violations


def test_detector_names_an_import_the_image_lacks(tmp_path: Path) -> None:
    libs = tmp_path / "libs"
    for name in ("alpha", "beta"):
        (libs / name / f"cogniverse_{name}").mkdir(parents=True)
        (libs / name / f"cogniverse_{name}" / "__init__.py").write_text("")
    (libs / "alpha" / "cogniverse_alpha" / "uses.py").write_text(
        "def f():\n    from cogniverse_beta.thing import y\n    return y\n"
    )
    (libs / "alpha" / "cogniverse_alpha" / "optional.py").write_text(
        "try:\n    import cogniverse_beta\nexcept ImportError:\n    cogniverse_beta = None\n"
    )
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM x\nCOPY libs/alpha ./libs/alpha\n")
    assert image_packages(dockerfile) == ["cogniverse_alpha"]
    assert image_import_violations(libs, dockerfile) == [
        ("alpha/cogniverse_alpha/uses.py", "cogniverse_beta")
    ]


def test_runtime_image_installs_every_package_it_imports() -> None:
    assert image_import_violations(LIBS, LIBS / "runtime" / "Dockerfile") == []


CHART_TEMPLATES = REPO_ROOT / "charts" / "cogniverse" / "templates"
RUNTIME_DOCKERFILE = LIBS / "runtime" / "Dockerfile"


def chart_module_packages(templates: Path) -> dict[str, list[str]]:
    """Each ``cogniverse_*`` package a chart template runs with ``python -m``,
    mapped to the sorted template files that run it."""
    found: dict[str, set[str]] = {}
    for template in sorted(templates.rglob("*.yaml")):
        for module in re.findall(
            r'"-m",\s*"(cogniverse_[a-z_]+)[a-z_.]*"', template.read_text()
        ):
            found.setdefault(module, set()).add(template.name)
    return {module: sorted(files) for module, files in sorted(found.items())}


def image_stage_packages(dockerfile: Path) -> list[list[str]]:
    """The workspace packages each stage of a Dockerfile copies in."""
    stages = re.split(r"^FROM .*$", dockerfile.read_text(), flags=re.M)[1:]
    return [
        [
            f"cogniverse_{name.replace('-', '_')}"
            for name in re.findall(r"^COPY (?:--\S+ )*libs/([a-z-]+) ", stage, re.M)
        ]
        for stage in stages
    ]


def test_detector_reads_the_modules_a_template_runs(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(
        'command: ["python", "-m", "cogniverse_alpha.gateway"]\n'
        'args: ["python", "-m",  "cogniverse_beta.cli.run"]\n'
        'other: ["python", "-m", "http.server"]\n'
    )
    (tmp_path / "b.yaml").write_text('x: ["python", "-m", "cogniverse_alpha.cli"]\n')
    assert chart_module_packages(tmp_path) == {
        "cogniverse_alpha": ["a.yaml", "b.yaml"],
        "cogniverse_beta": ["a.yaml"],
    }


def test_detector_reads_each_stage_of_a_dockerfile(tmp_path: Path) -> None:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM x AS builder\n"
        "COPY libs/alpha ./libs/alpha\n"
        "COPY libs/beta-two ./libs/beta-two\n"
        "FROM y\n"
        "COPY --from=builder /app/.venv /app/.venv\n"
        "COPY --chown=u:u libs/alpha ./libs/alpha\n"
    )
    assert image_stage_packages(dockerfile) == [
        ["cogniverse_alpha", "cogniverse_beta_two"],
        ["cogniverse_alpha"],
    ]


def test_chart_runs_only_modules_the_runtime_image_holds() -> None:
    """Every module a chart pod starts with ``python -m`` is in both stages of
    the runtime image: installed by the builder, present in the image run."""
    run = chart_module_packages(CHART_TEMPLATES)
    assert sorted(run) == ["cogniverse_messaging", "cogniverse_runtime"]
    builder, final = image_stage_packages(RUNTIME_DOCKERFILE)
    assert {module: (module in builder, module in final) for module in run} == {
        "cogniverse_messaging": (True, True),
        "cogniverse_runtime": (True, True),
    }


def test_runtime_image_stages_copy_the_same_packages() -> None:
    builder, final = image_stage_packages(RUNTIME_DOCKERFILE)
    assert builder == final
